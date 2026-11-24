"""Camera Calibration 2 (several cameras), camParams and Camera Params Convert."""

import gc
import math
import time
import tkinter as tk

import cv2
import numpy as np
import pytest

from node_editor import cam_params as cp
from node_editor import project_data, tooltip
from node_editor.nodes.camera_calibration2_node import CameraCalibration2Node, merge_shared_rows
from node_editor.nodes.camera_calibration_node import new_row
from node_editor.nodes.camera_params_convert_node import CameraParamsConvertNode

SIZE = (1000, 800)
K_TRUE = [np.array([[900.0, 0, 500], [0, 900, 400], [0, 0, 1]]),
          np.array([[1200.0, 0, 510], [0, 1200, 390], [0, 0, 1]])]
POSES = [(np.array([0.3, -0.4, 0.05]), np.array([-200.0, -150, 2500])),
         (np.array([0.25, 0.45, -0.1]), np.array([-300.0, -100, 2800]))]


def _scene():
    rng = np.random.default_rng(3)
    obj = rng.uniform([0, 0, 0], [1000, 800, 600], size=(30, 3))
    imgs = []
    for K, (rv, tv) in zip(K_TRUE, POSES):
        p, _ = cv2.projectPoints(obj, rv, tv, K, None)
        imgs.append(p.reshape(-1, 2))
    imgs[1][:3] = np.nan                      # camera 2 does not see the first three points
    return obj, imgs


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    # one Tk root for the module: several roots in one process fail now and then
    old = tooltip._SETTINGS
    tooltip._SETTINGS = tmp_path_factory.mktemp("tips") / "settings.json"
    gc.collect()
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()
    tooltip._SETTINGS = old


def _node(root, nid="n2"):
    node = CameraCalibration2Node(nid, tk.Canvas(root, width=300, height=200))
    node.build_body()
    return node


def _inputs():
    obj, imgs = _scene()
    images = [np.zeros((SIZE[1], SIZE[0], 3), np.uint8) for _ in range(2)]
    return {"images": images, "obj_ptss": obj, "img_ptss": imgs}


def _solved_node(root):
    node = _node(root)
    node._follow_var.set(True)
    for name, var in node._fix_vars.items():          # exact data, one view: fix the distortion
        var.set(name not in ("fx", "fy", "cx", "cy"))   # (camera 2 copies these settings)
    out = node.compute(_inputs())
    return node, out


def test_cam_params_pack_unpack_stack():
    v = cp.pack((640, 480), [0.1, 0.2, 0.3], [1, 2, 3], np.eye(3) * 2, [0.1, -0.2, 0, 0, 0])
    assert v.shape == (22,)
    c = cp.unpack(v)
    assert c["size"] == (640, 480) and np.allclose(c["rvec"].ravel(), [0.1, 0.2, 0.3])
    assert c["D"].shape == (1, 5) and np.allclose(c["K"], np.eye(3) * 2)
    w = cp.pack((10, 10), None, None, np.eye(3), np.arange(1, 9) * 0.01)
    s = cp.stack([v, None, w])
    assert s.shape == (3, 25) and np.all(np.isnan(s[1]))
    assert np.allclose(s[0, 22:], 0)                  # zero padding
    parts = cp.split(s)
    assert parts[1] is None and cp.unpack(parts[0])["D"].shape == (1, 5)   # padding trimmed again
    assert cp.unpack(parts[2])["rvec"] is None and cp.unpack(parts[2])["D"].shape == (1, 8)
    assert len(cp.split(v)) == 1 and len(cp.split([v, w])) == 2


def test_merge_shared_rows_keeps_own_fields_and_local_rows():
    src = [new_row(1, "A", 0, 0, 0, u=1, v=1), new_row(3, "C", 1, 2, 3), new_row(2, "B", 5, 5, 5, u=2, v=2)]
    dst = [new_row(1, "A", 0, 0, 0, u=10, v=11), new_row(9, "L1_01", u=5, v=5, line="L1"),
           new_row(2, "B", 4, 4, 4, u=20, v=21), new_row(7, "gone", 1, 1, 1, u=3, v=3)]
    out = merge_shared_rows(src, dst)
    assert [r["id"] for r in out] == [1, 9, 3, 2]
    assert out[0]["u"] == 10 and out[3]["X"] == "5" and out[3]["u"] == 20 and math.isnan(out[2]["u"])


def test_two_cameras_from_list_pins(root):
    node, out = _solved_node(root)
    assert len(node._cams) == 2
    cams = cp.split(out["cam_params"])
    assert out["cam_params"].shape[0] == 2 and len(out["obj_pts"]) == 2
    for k in range(2):
        c = cp.unpack(cams[k])
        assert c["size"] == SIZE
        assert np.allclose(c["K"], K_TRUE[k], atol=0.5), c["K"]
        assert np.allclose(c["rvec"].ravel(), POSES[k][0], atol=1e-4)
        assert np.allclose(c["tvec"].ravel(), POSES[k][1], atol=0.5)
    assert np.all(out["rms"] < 1e-3)
    assert len(out["img_pts"][1]) == 27               # three points not seen by camera 2
    # the rows are shared: same ids / names / X Y Z in both cameras
    rows0, rows1 = node.rows, node._cams[1]["state"]["rows"]
    assert [(r["id"], r["X"]) for r in rows0] == [(r["id"], r["X"]) for r in rows1]


def test_shared_edit_marks_other_camera_stale_and_roundtrip(root):
    node, _out = _solved_node(root)
    node.edit_cell(0, "X", "12.5")
    st = node._cams[1]["state"]
    assert st["rows"][0]["X"] == "12.5" and st["_res"]["stale"]
    # a camera-only line point stays in its camera
    node.rows.append(new_row(node._new_id(), "L1_01", u=5, v=6, line="L1"))
    node._changed()
    assert not any(r["name"] == "L1_01" for r in st["rows"])

    project_data.begin_save()
    params = node.get_params()
    project_data.begin_load(project_data.end_save())
    other = _node(root, "n3")
    other.set_params(params)
    project_data.end_load()
    assert len(other._cams) == 2 and other._cams[1]["name"] == "Camera 2"
    assert [r["id"] for r in other.rows if r["X"]] == [r["id"] for r in other._cams[1]["state"]["rows"]]
    assert other._next_id > max(r["id"] for r in other.rows)
    with other._as_camera(1):
        assert other._res is not None and abs(other._res["K"][0][0] - 1200) < 1


def test_inspector_switch_add_remove_and_3d(root, monkeypatch):
    node, _out = _solved_node(root)
    node.open_inspector()
    root.update()
    node._rnb.select(2)                                 # 3D tab
    root.update()
    scene, msg = node._scene_3d()
    assert msg == "" and sum(1 for p in scene if p[0] == "text" and p[2].startswith("Camera")) == 2
    rows_cam1 = len(node.rows)
    assert node._switch_camera(1)
    root.update()
    assert node._cur == 1 and node._right_tab() == "3D" and node._cam_var.get().startswith("2:")
    assert abs(node._res["K"][0][0] - 1200) < 1
    node._on_add_camera()
    root.update()
    assert node._cur == 2 and len(node.rows) == rows_cam1 and all(math.isnan(r["u"]) for r in node.rows)
    node._solve_state = {"finished": False}             # a running job blocks the switch
    assert not node._switch_camera(0) and node._cur == 2
    node._solve_state = None
    import tkinter.messagebox as mb
    monkeypatch.setattr(mb, "askyesno", lambda *a, **k: True)
    node._on_remove_camera()
    root.update()
    assert len(node._cams) == 2 and node._cur == 1
    node.close_inspector()


def test_convert_node_split_and_pack(root):
    conv = CameraParamsConvertNode("c1", tk.Canvas(root))
    conv.build_body()
    v0 = cp.pack(SIZE, POSES[0][0], POSES[0][1], K_TRUE[0], np.zeros(5))
    v1 = cp.pack(SIZE, POSES[1][0], POSES[1][1], K_TRUE[1], np.zeros(8))
    out = conv.compute({"cam_params": cp.stack([v0, v1])})
    assert isinstance(out["cmat"], list) and np.allclose(out["cmat"][1], K_TRUE[1])
    assert out["dvec"][0].shape == (1, 5)
    conv._camera_var.set("2")
    out = conv.compute({"cam_params": cp.stack([v0, v1])})
    assert out["cmat"].shape == (3, 3) and out["cam_params"].shape == (1, 25)
    conv._camera_var.set("all")
    packed = conv.compute({"img_size": np.array(SIZE), "rvec": np.stack([p[0] for p in POSES]),
                           "tvec": np.stack([p[1] for p in POSES]), "cmat": K_TRUE[0], "dvec": np.zeros((1, 5))})
    assert packed["cam_params"].shape == (2, 22)
    assert np.allclose(cp.unpack(packed["cam_params"][1])["tvec"].ravel(), POSES[1][1])
    assert conv.compute({}) == {}                      # nothing connected: error, no output


# ── Points tab: spreadsheet paste, click switch; Image tab path; video frames ──

def test_paste_block_at_cell_like_a_spreadsheet(root, monkeypatch):
    node, _out = _solved_node(root)
    n = len(node.rows)
    assert node.paste_block(1, "X", [["1", "2", "3"], ["4", "5", "6", "7", "8"]])
    assert (node.rows[1]["X"], node.rows[1]["Z"]) == ("1", "3")
    assert node.rows[2]["u"] == 7 and node.rows[2]["v"] == 8 and len(node.rows) == n
    other = node._cams[1]["state"]["rows"]
    assert other[1]["X"] == "1" and other[2]["X"] == "4"          # shared coordinates follow
    assert other[2]["u"] != 7                                    # image points stay per camera
    # past the end: rows are added; a bad number changes nothing
    assert node.paste_block(n - 1, "name", [["Q1", "0", "0", "0"], ["Q2", "1", "1", "1"]])
    assert len(node.rows) == n + 1 and node.rows[-1]["name"] == "Q2"
    before = [dict(r) for r in node.rows]
    assert not node.paste_block(0, "u", [["1", "x"]])
    assert not node.paste_block(0, "line", [["a", "1", "2"]])      # wider than the columns to the right
    assert [dict(r) for r in node.rows] == before


def test_click_switch_path_box_and_no_move_buttons(root, monkeypatch):
    node, _out = _solved_node(root)
    node._image_path = "pics/left.png"
    node.open_inspector()
    root.update()
    texts = [w.cget("text") for w in node._find(node._inspector_body, tk.Button)]
    assert "Up" not in texts and "Down" not in texts and "Add video/images..." in texts
    node._pin_image = None
    node._update_image_source_label()
    assert node._img_path_var.get() == "pics/left.png"
    node._click_var.set(False)
    n = len(node.rows)
    node._on_image_click(10.0, 10.0, None)
    assert len(node.rows) == n and node._hit_point(0, 0) is None
    node._click_var.set(True)
    import tkinter.messagebox as mb
    asked = []
    monkeypatch.setattr(mb, "askyesno", lambda title, text, **k: asked.append(text) or False)
    node._on_image_click(10.0, 10.0, None)                      # 'ask first': No -> nothing added
    assert len(node.rows) == n and "Add a new row" in asked[-1]
    monkeypatch.setattr(mb, "askyesno", lambda *a, **k: True)
    node._on_image_click(10.0, 10.0, None)
    assert len(node.rows) == n + 1
    # a dragged point goes back when the move is not confirmed
    r = node.rows[3]
    u0, v0 = r["u"], r["v"]
    monkeypatch.setattr(mb, "askyesno", lambda title, text, **k: asked.append(text) or False)
    node._on_image_drag(3, u0 + 20, v0 + 5, done=False)
    node._on_image_drag(3, u0 + 40, v0 + 9, done=True)
    assert (r["u"], r["v"]) == (u0, v0) and asked[-1].startswith(f"Move {r['name']} from")
    monkeypatch.setattr(mb, "askyesno", lambda *a, **k: True)
    node._on_image_drag(3, u0 + 40, v0 + 9, done=True)
    assert (r["u"], r["v"]) == (u0 + 40, v0 + 9)
    node._sheet.select([])                                      # nothing selected: a click adds a row
    node._ask_edit_var.set(False)                               # 'ask first' off: no question
    monkeypatch.setattr(mb, "askyesno", lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked")))
    node._on_image_click(12.0, 12.0, None)
    assert len(node.rows) == n + 2
    node.close_inspector()


def test_video_frames_detected_in_order_without_keeping_images(tmp_path):
    import threading
    from node_editor.chessboard_detect import _detect_worker, _read_rgb, expand_videos, split_frame_path
    from test_camera_calibration_search import POSES as BOARD_POSES, SIZE as BSIZE, render_view
    video = str(tmp_path / "board.avi")
    wr = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 10, BSIZE)
    for k in range(12):
        img = render_view(*BOARD_POSES[k % 5])
        wr.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img)
    wr.release()
    paths = expand_videos([video], 3)
    assert [split_frame_path(p)[1] for p in paths] == [0, 3, 6, 9]
    cfg = {"ncol": 11, "nrow": 8, "detect_flags": cv2.CALIB_CB_ADAPTIVE_THRESH, "max_width": 0, "subpix_win": 0,
           "subpix_criteria": (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001), "threads": 4}
    state = {"cancel": threading.Event(), "done": 0, "found": 0, "results": None, "error": None,
             "finished": False}
    _detect_worker({"paths": paths, "indices": list(range(len(paths))), "cfg": cfg}, state)
    assert state["error"] is None and state["found"] == 4
    assert all("gray" not in r and "image" not in r for r in state["results"])
    rgb = _read_rgb(paths[2])                                  # frame 6 for the Image view
    assert rgb is not None and rgb.shape[:2] == (BSIZE[1], BSIZE[0])


# ── Network (all cameras solved together) ──

def _network_node(root, wrong=None):
    import test_network_engine as tn
    P, cams = tn._scene(wrong=wrong)
    node = _node(root, "net")
    while len(node._cams) < 3:
        node._add_camera()
    node.rows = [new_row(node._new_id(), f"P{i}", "?", "?", "?") for i in range(40)]
    node._changed()
    for k, cam in enumerate(cams):
        with node._as_camera(k):
            for r in node.rows:
                if r["name"] in cam.obs:
                    r["u"], r["v"] = cam.obs[r["name"]][:2]
            node._size_vars[0].set(str(tn.SIZE[0]))
            node._size_vars[1].set(str(tn.SIZE[1]))
            for name, var in node._fix_vars.items():          # distortion known (start = truth), focal free
                var.set(name not in ("fx",))
            node._aspect_var.set(True)
            node._init_vars["fx"].set(str(1.03 * tn.K_TRUE[k][0, 0]))
            node._init_vars["fy"].set(str(1.03 * tn.K_TRUE[k][1, 1]))
            for j, n in enumerate(("k1", "k2", "p1", "p2", "k3")):
                node._init_vars[n].set(str(tn.D_TRUE[k][j]))
            for n, v in (("cx", tn.K_TRUE[k][0, 2]), ("cy", tn.K_TRUE[k][1, 2])):
                node._init_vars[n].set(str(v))
            node._refresh_all()
    d = float(np.linalg.norm(P[10] - P[20]))
    node._net_cfg.update(distances=[{"a": "P10", "b": "P20", "dist": d, "std": 0.5, "check": False},
                                    {"a": "P11", "b": "P30", "dist": float(np.linalg.norm(P[11] - P[30])),
                                     "std": 0.5, "check": True}],
                         datum="321", d_origin="P0", d_x="P1", d_plane="P2")
    return node, P


def _wait_net(root, node):
    import time
    t0 = time.time()
    while node._net_state is not None and not node._net_state["finished"]:
        root.update()
        time.sleep(0.02)
        assert time.time() - t0 < 60
    t1 = time.time()
    while time.time() - t1 < 0.3:                       # the result is taken over by an after() callback
        root.update()
        time.sleep(0.02)


def test_network_solve_with_unknown_points_321_and_scale_bar(root):
    import test_network_engine as tn
    from node_editor import network_engine as ne
    node, P = _network_node(root)
    assert all(info["kind"] == "unused" for info in node._infos)       # '? ? ?' waits for the network
    node.open_inspector()
    root.update()
    node._net_on_solve()
    _wait_net(root, node)
    assert node._net is not None and node._net["datum"] == "321", node._net_ui["status"].get()
    R, O = ne.frame_321(P[0], P[1], P[2])
    for k in range(3):
        with node._as_camera(k):
            assert abs(node._res["K"][0][0] - tn.K_TRUE[k][0, 0]) / tn.K_TRUE[k][0, 0] < 0.03
            C = -cv2.Rodrigues(np.array(node._res["points_pose"][0]))[0].T @ np.array(node._res["points_pose"][1])
            truth = R @ (tn.CENTERS[k] - O)                   # fx is weak here (3 cameras, 1 scale bar)
            assert np.linalg.norm(C - truth) < 0.05 * np.linalg.norm(truth)
    r20 = next(r for r in node.rows if r["name"] == "P20")
    assert r20["net"] is not None and np.linalg.norm(np.array(r20["net"]) - R @ (P[20] - O)) < 25
    assert node._infos[20]["kind"] == "point"                          # now a known point in every camera
    text, _fg, _bg = node.cell(20, "X")
    assert "?" in text and "\u2192" in text
    assert "check" in node._net["report"] and node._net_ui["dist_tree"].get_children()
    scene, msg = node._scene_3d()
    assert msg == "" and sum(1 for p in scene if p[0] == "text" and p[2].startswith("Camera")) == 3
    # save / load keeps the solution and the scale bars
    project_data.begin_save()
    params = node.get_params()
    project_data.begin_load(project_data.end_save())
    other = _node(root, "net2")
    other.set_params(params)
    project_data.end_load()
    assert len(other._net_cfg["distances"]) == 2
    r20b = next(r for r in other.rows if r["name"] == "P20")
    assert r20b["net"] is not None and np.allclose(r20b["net"], r20["net"])
    node.close_inspector()


def test_network_lists_a_wrong_click_and_drops_it(root):
    node, _P = _network_node(root, wrong=(1, "P15"))
    node._net_cfg["loss"] = "huber"
    node.open_inspector()
    root.update()
    node._net_on_solve()
    _wait_net(root, node)
    sus = node._net["suspicious"]
    rid15 = next(r["id"] for r in node.rows if r["name"] == "P15")
    assert sus and sus[0][0] == 1 and sus[0][1] == rid15
    node._net_ui["sus_tree"].selection_set("0")
    node._net_drop_suspicious()
    assert not next(r for r in node._cams[1]["state"]["rows"] if r["id"] == rid15)["use"]
    assert next(r for r in node.rows if r["id"] == rid15)["use"]       # still used in camera 1
    node.close_inspector()


# ── Detect: ArUco markers and natural features ──

def _detect_node(root, with_markers=True):
    import test_autopoints_engine as ta
    base = ta._texture(3)
    if with_markers:
        base, placed = ta._with_markers(base)
    node = _node(root, "det")
    while len(node._cams) < 3:
        node._add_camera()
    views = ta._views(base)
    for k, v in enumerate(views):
        with node._as_camera(k):
            node._file_image = cv2.cvtColor(v, cv2.COLOR_GRAY2RGB)
            node._refresh_all()
    return node, ta


def _wait_feat(root, node):
    """Pump Tk until the node's background detection (progress dialog) is done."""
    import time
    t0 = time.time()
    while node._feat_state is not None:
        root.update()
        time.sleep(0.02)
        assert time.time() - t0 < 120
    root.update()


def test_detect_aruco_makes_shared_rows_in_every_camera(root):
    node, ta = _detect_node(root)
    node.open_inspector()
    root.update()
    node._det_aruco()
    _wait_feat(root, node)
    names = [r["name"] for r in node.rows]
    assert names == ["ARUCO_4X4_50_ID0", "ARUCO_4X4_50_ID1", "ARUCO_4X4_50_ID2"]
    assert all(r["src"] == "aruco" and r["X"] == "?" for r in node.rows)
    _b, placed = ta._with_markers(ta._texture(3))
    for k in range(3):
        rows = node._cam_attr(k, "rows")
        r1 = next(r for r in rows if r["name"] == "ARUCO_4X4_50_ID1")
        assert np.linalg.norm(np.array([r1["u"], r1["v"]]) - ta._map(ta.HOMS[k], placed[1])) < 1.0
    node.rows[0]["X"] = "100"                                  # typed coordinates survive a new detection
    node._changed()
    node._det_ui["aruco_mode"].set("corners")
    node._det_aruco()
    _wait_feat(root, node)
    assert node.rows[0]["X"] == "100" and len(node.rows) == 3 + 12
    assert node.cell(0, "src")[0] == "aruco"
    node.close_inspector()


def test_find_features_matches_view_accept_reject_and_roundtrip(root):
    node, ta = _detect_node(root, with_markers=False)
    node._cams[0]["feat_box"] = [50.0, 50.0, 850.0, 650.0]
    node.open_inspector()
    root.update()
    node._det_ui["n_max"].set("60")
    node._det_features()
    _wait_feat(root, node)
    tracks = node._feat["tracks"]
    assert 20 <= len(tracks) <= 60, node._det_ui["feat_info"].get()
    assert node._right_tab() == "Matches"
    node._match_draw()
    items = node._match_items_cache
    assert items and all(it[0] == "suggested" for it in items)
    # click on the first suggestion's left point, accept it with the button
    kind, key, pa, pb = items[0]
    ox, oy, s = node._match_geom[0]

    class Ev:
        x, y = ox + (pa[0] + 0.5) * s, oy + (pa[1] + 0.5) * s
    node._match_click(Ev)
    assert node._match_sel == (True, key)
    t = dict(tracks[key])
    node._match_accept()
    r = node.rows[-1]
    assert r["name"] == "F001" and r["src"] == "feature" and len(node._feat["tracks"]) == len(tracks) - 1
    for k, (u, v) in t.items():
        rk = next(x for x in node._cam_attr(k, "rows") if x["id"] == r["id"])
        assert (rk["u"], rk["v"]) == (u, v)
    n = len(node._feat["tracks"])
    node._match_sel = (True, 0)
    node._match_reject()                                       # forget a suggestion
    assert len(node._feat["tracks"]) == n - 1
    node._match_sel = (False, r["id"])
    node._match_reject()                                       # delete an accepted feature row everywhere
    assert not any(x["id"] == r["id"] for k in range(3) for x in node._cam_attr(k, "rows"))
    node._det_accept([0, 1, 2])
    project_data.begin_save()
    params = node.get_params()
    project_data.begin_load(project_data.end_save())
    other = _node(root, "det2")
    other.set_params(params)
    project_data.end_load()
    assert len(other._feat["tracks"]) == len(node._feat["tracks"])
    assert [x.get("src") for x in other.rows] == ["feature"] * 3
    assert other._cams[0]["feat_box"] == [50.0, 50.0, 850.0, 650.0]
    node.close_inspector()


def test_delete_key_asks_first_and_outside_points_are_invalid(root, monkeypatch):
    import tkinter.messagebox as mb
    node, _out = _solved_node(root)
    node.open_inspector()
    root.update()
    n = len(node.rows)
    asked = []
    monkeypatch.setattr(mb, "askyesno", lambda title, text, **k: asked.append(text) or False)
    node._sheet.select([0, 1])
    node.delete_selected(confirm=True)                                            # what the Delete key calls
    assert len(node.rows) == n and asked and "EVERY camera" in asked[0]          # 'No': nothing deleted
    monkeypatch.setattr(mb, "askyesno", lambda *a, **k: True)
    node._sheet.select([0])
    node.delete_selected(confirm=True)
    assert len(node.rows) == n - 1
    node.delete_selected()                                                        # the button does not ask
    node.close_inspector()


def test_use_follows_the_image_point_unless_set_by_hand(root):
    node, _out = _solved_node(root)
    node.open_inspector()
    root.update()
    r = node.rows[0]
    for bad in ("-50", "1000", "NULL", "nan", "N/A", "#N/A", "None", ""):     # 1000 = image width: outside
        node.edit_cell(0, "u", "100")
        assert r["use"], bad                                    # a usable point: 'use' on again by itself
        node.edit_cell(0, "u", bad)
        assert not r["use"] and r.get("auto_off"), bad          # missing / outside: 'use' off by itself
        assert node._infos[0]["kind"] == "unused"
    node.edit_cell(0, "u", "999.4")                             # last pixel column: inside
    assert r["use"]
    node.edit_cell(0, "u", "-0.6")
    assert not r["use"]
    node.toggle_use(0)                                          # the user ticks it anyway: kept
    assert r["use"] and r.get("use_by_hand")
    node._changed()
    assert r["use"]
    # another camera: a shared point without image point there is off there, on again once clicked
    rows1 = node._cams[1]["state"]["rows"]
    unseen = [x for x in rows1 if not np.isfinite(x["u"])]
    assert unseen and all(not x["use"] for x in unseen)
    with node._as_camera(1):
        x = next(q for q in node.rows if q["id"] == unseen[0]["id"])
        x["u"], x["v"] = 300.0, 200.0
        node._changed()
        assert x["use"]
    # the automatic state survives saving
    project_data.begin_save()
    params = node.get_params()
    project_data.begin_load(project_data.end_save())
    other = _node(root, "use2")
    other.set_params(params)
    project_data.end_load()
    assert other.rows[0].get("use_by_hand") and other.rows[0]["use"]
    o1 = other._cams[1]["state"]["rows"]
    assert all(q.get("auto_off") for q in o1 if not np.isfinite(q["u"]))
    node.close_inspector()


def test_checker_targets_go_into_the_table_unlink_rename_and_redetect(root):
    import test_checker_targets as tc
    img, centres = tc._scene(4, markers=True)
    node = _node(root, "ck")
    while len(node._cams) < 3:
        node._add_camera()
    for k, v in enumerate(tc._views(img)):
        with node._as_camera(k):
            node._file_image = cv2.cvtColor(v, cv2.COLOR_GRAY2RGB)
            node._refresh_all()
    node.open_inspector()
    root.update()
    node._det_ui["aruco_mode"].set("corners")
    node._det_aruco()                                          # 8 mapped points: predictions + epipolar lines
    _wait_feat(root, node)
    node._det_ui["ck_size"].set(str(tc.SQ))
    node._det_checkers()
    _wait_feat(root, node)
    ck = [r for r in node.rows if r.get("src") == "checker" and r["X"] == "?"]
    assert len(ck) >= 28 and ck[0]["name"] == "CT001", node._det_ui["ck_info"].get()
    assert not any(r["use"] for r in ck)                       # 'use' off: the user checks them first
    assert not [t for t, k in zip(node._feat["tracks"], node._feat_kinds()) if k == "checker"]   # no suggestions
    for r in ck:                                               # one physical target per shared point
        ids = set()
        for k in range(3):
            q = next(x for x in node._cam_attr(k, "rows") if x["id"] == r["id"])
            if np.isfinite(q["u"]):
                ids.add(int(np.argmin(np.linalg.norm(tc._map(tc.HOMS[k], centres) - [q["u"], q["v"]], axis=1))))
        assert len(ids) == 1
    n_rows = [len(node._cam_attr(k, "rows")) for k in range(3)]
    # 'show' filter, 'Use selected'
    node._row_filter.set("checker: matched (shared)")
    assert len(node.visible_rows()) == len(ck)
    node._sheet.select(node.visible_rows()[:5])
    node._use_selected(True)
    assert sum(r["use"] for r in ck) == 5 and all(r.get("use_by_hand") for r in ck[:5])
    node._row_filter.set("all rows")
    # rename one target (it stays the same point in every camera), detect again: no duplicates, edits kept
    i = node.rows.index(ck[0])
    node.edit_cell(i, "name", "Wall_A")
    node._det_checkers()
    _wait_feat(root, node)
    assert [len(node._cam_attr(k, "rows")) for k in range(3)] == n_rows
    assert any(r["name"] == "Wall_A" for r in node._cam_attr(2, "rows"))
    assert sum(r["use"] for r in node.rows if r.get("src") == "checker") == 5
    # a wrong match in camera 1: unlink it; rename it back: matched again
    r = next(x for x in node.rows if x["name"] == "CT002")
    u0, v0 = r["u"], r["v"]
    node._sheet.select([node.rows.index(r)])
    node._unlink_selected()
    loc = next(x for x in node.rows if x["name"] == "CT002_C1")
    assert (loc["u"], loc["v"]) == (u0, v0) and loc["X"] == "" and not np.isfinite(r["u"])
    other = next(x for x in node._cam_attr(1, "rows") if x["name"] == "CT002")
    assert np.isfinite(other["u"])                             # the other cameras are unchanged
    node.edit_cell(node.rows.index(loc), "name", "CT002")
    r = next(x for x in node.rows if x["name"] == "CT002")
    assert (r["u"], r["v"]) == (u0, v0) and sum(1 for x in node.rows if x["name"] == "CT002") == 1
    node.close_inspector()


def test_points_of_single_cameras_with_one_name_become_one_point(root):
    node = _node(root, "one")
    node._add_camera()
    node.rows.append(new_row(node._new_id(), "T9", u=10, v=20))
    node._changed()
    with node._as_camera(1):
        node.rows.append(new_row(node._new_id(), "T9", u=30, v=40))
        node._changed()
    a = next(r for r in node.rows if r["name"] == "T9")
    b = next(r for r in node._cam_attr(1, "rows") if r["name"] == "T9")
    assert a["id"] == b["id"] and a["X"] == b["X"] == "?" and (a["u"], b["u"]) == (10, 30)


def test_matches_view_pans_and_zooms_each_image_and_lines_follow(root):
    node, ta = _detect_node(root)
    node.open_inspector()
    root.update()
    node._inspector_win.geometry("1300x800")
    root.update()
    node._det_aruco()
    _wait_feat(root, node)
    for t in node._rnb.tabs():
        if node._rnb.tab(t, "text") == "Matches":
            node._rnb.select(t)
    root.update()
    node._match_draw()
    c = node._det_ui["match_canvas"]
    W = c.winfo_width()
    fit = [tuple(g) for g in node._match_geom]
    kind, key, pa, pb = node._match_items_cache[0]

    class Ev:
        def __init__(self, x, y, delta=0):
            self.x, self.y, self.delta, self.num, self.state = x, y, delta, None, 0
    xa, ya = node._match_screen(0, pa)
    node._match_wheel(Ev(xa, ya, delta=120))                  # zoom the LEFT image at that point
    node._match_wheel(Ev(xa, ya, delta=120))
    g0 = node._match_geom[0]
    assert g0[2] > fit[0][2] * 1.5 and node._match_geom[1] == fit[1]          # the right image did not change
    q = node._match_screen(0, pa)
    assert q is not None and abs(q[0] - xa) < 1e-6 and abs(q[1] - ya) < 1e-6   # the point under the mouse stays
    # pan the right image by dragging; its end of the line moves with it, the left end stays
    xb, yb = node._match_screen(1, pb)
    node._match_press(Ev(W * 0.75, 200))
    node._match_drag(Ev(W * 0.75 + 30, 200 + 20))
    node._match_release(Ev(W * 0.75 + 30, 200 + 20))
    q = node._match_screen(1, pb)
    assert abs(q[0] - (xb + 30)) < 1e-6 and abs(q[1] - (yb + 20)) < 1e-6
    assert node._match_sel is None                            # a drag is not a click
    node._match_press(Ev(W * 0.75, 200))                      # drag the right image far away: its ends hide
    node._match_drag(Ev(W * 0.75 + 5000, 200))
    node._match_release(Ev(W * 0.75 + 5000, 200))
    assert node._match_screen(1, pb) is None
    node._match_fit(None)                                     # 'Fit both images'
    assert all(abs(g[2] - f) < 1e-9 for g, f in zip(node._match_geom, node._match_fit_scale))
    node.close_inspector()


def test_lines_edges_detect_pick_and_add_points_on_the_bent_edge(root):
    import test_lines_engine as tl
    img = tl._distorted(tl._ideal())
    node = _node(root, "ln")
    node._file_image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    node.open_inspector()
    root.update()
    frames = [w for w in node._det_tab_inner.pack_slaves() if isinstance(w, tk.LabelFrame)]   # display order
    assert [f.cget("text").split(" (")[0] for f in frames] == [
        "Everything at once", "Checker targets", "ArUco markers", "Lines / edges", "Natural features"]
    node._det_ui["ln_min_len"].set("60")
    node._ln_detect()
    _wait_feat(root, node)
    assert node._segs[0] is not None and len(node._segs[0])
    node._ln_toggle_pick(True)
    curve = tl._true_curve((0, 159.5), (899, 159.5))
    mid = curve[len(curve) // 2]
    n_rows = len(node.rows)
    node._on_image_click(float(mid[0]), float(mid[1]), None)    # selects the segment, adds no point
    assert len(node._seg_sel) == 1 and len(node.rows) == n_rows
    node._det_ui["ln_points"].set("12")
    node._ln_add()
    rows = [r for r in node.rows if r["line"] == "L1"]
    assert len(rows) == 12 and rows[0]["name"] == "L1_01" and rows[0]["src"] == "line"
    pts = np.array([(r["u"], r["v"]) for r in rows])
    assert tl._dist_to_curve(pts, curve).max() < 0.3
    assert all(node._infos[node.rows.index(r)]["kind"] == "line" for r in rows)
    node._ln_toggle_pick(False)
    node.close_inspector()


def test_detect_all_runs_everything_and_lists_next_steps(root):
    node, ta = _detect_node(root)
    node.open_inspector()
    root.update()
    text0 = node._det_ui["next"].get()
    assert "[x]" in text0 and "common points" in text0
    node._det_ui["n_max"].set("50")
    node._det_all()
    _wait_feat(root, node)
    assert [r["name"] for r in node.rows][:3] == ["ARUCO_4X4_50_ID0", "ARUCO_4X4_50_ID1", "ARUCO_4X4_50_ID2"]
    kinds = node._feat_kinds()
    assert kinds.count("feature") > 10
    assert all(node._segs.get(k) is not None for k in range(3))
    text = node._det_ui["next"].get()
    assert "suggestion(s) to review" in text and "SCALE" in text and "DATUM" in text
    assert node._right_tab() == "Matches"
    node.close_inspector()


def test_progress_dialog_shows_text_times_and_performance(root):
    import time
    from node_editor import job_progress as jp
    node = _node(root, "pg")
    node.open_inspector()
    root.update()
    got = []

    def work(job):
        for k in range(8):
            job.step(k, 8, f"step {k} of the test", f"{100 + k} widgets/s")
            time.sleep(0.12)
        return "result"
    jp.run_job(node, "Test job", work, got.append)
    t0, seen = time.time(), None
    while not got and time.time() - t0 < 10:
        root.update()
        time.sleep(0.02)
        tops = [w for w in node._inspector_win.winfo_children() if isinstance(w, tk.Toplevel)]
        for w in tops:
            texts = [c.cget("text") for f in w.winfo_children() for c in f.winfo_children()
                     if c.winfo_class() == "Label"]
            if any("widgets/s" in x for x in texts):
                seen = texts
    assert got == ["result"]
    assert seen is not None and any("elapsed" in x and "remaining" in x for x in seen)
    assert any(x.startswith("step ") for x in seen)
    node.close_inspector()


def test_same_name_in_other_cameras_is_the_same_3d_point(root):
    node = _node(root, "nm")
    node._add_camera()
    node.rows = [new_row(node._new_id(), "P1", "10", "20", "30", u=100, v=100)]
    node._changed()
    # camera 2: a row clicked there with the same name but no X, Y, Z yet
    with node._as_camera(1):
        node.rows.append(new_row(node._new_id(), "Q7", u=50, v=60))
        node._changed()
    # camera 1 now types Q7's coordinates under that name in a NEW row
    node.rows.append(new_row(node._new_id(), "Q7", "1", "2", "3", u=70, v=80))
    node._changed()
    r1 = next(r for r in node.rows if r["name"] == "Q7")
    rows2 = node._cams[1]["state"]["rows"]
    q2 = [r for r in rows2 if r["name"] == "Q7"]
    assert len(q2) == 1 and q2[0]["id"] == r1["id"] and (q2[0]["X"], q2[0]["Y"], q2[0]["Z"]) == ("1", "2", "3")
    assert (q2[0]["u"], q2[0]["v"]) == (50, 60)              # camera 2 keeps its own image point
    # editing X in camera 2 changes it in camera 1 (same point)
    with node._as_camera(1):
        i = next(i for i, r in enumerate(node.rows) if r["name"] == "Q7")
        node.edit_cell(i, "X", "1.5")
    assert r1["X"] == "1.5"
    # conflicting coordinates under one name: the camera being edited wins
    with node._as_camera(1):
        node.rows.append(new_row(node._new_id(), "P1", "11", "21", "31", u=5, v=5))
        node.rows = [r for r in node.rows if not (r["name"] == "P1" and r["X"] == "10")]
        node._changed()
    p1 = [r for r in node.rows if r["name"] == "P1"]
    assert len(p1) == 1 and p1[0]["X"] == "11"
    # line points with equal names stay per camera
    node.rows.append(new_row(node._new_id(), "L1_01", u=1, v=1, line="L1"))
    node._changed()
    with node._as_camera(1):
        node.rows.append(new_row(node._new_id(), "L1_01", u=9, v=9, line="L1"))
        node._changed()
        ids2 = [r["id"] for r in node.rows if r["name"] == "L1_01"]
    assert ids2 != [r["id"] for r in node.rows if r["name"] == "L1_01"]


def test_grid_segments_with_both_ends_outside_the_image_are_not_drawn(root):
    from node_editor.nodes.camera_calibration_node import visible_runs
    pl = np.array([[-50, 10], [-10, 10], [5, 10], [50, 10], [120, 10], [130, 10], [np.nan, 1], [5, 5], [6, 6]])
    runs = visible_runs(pl, (100, 80))
    assert [r.tolist() for r in runs] == [[[-10, 10], [5, 10], [50, 10], [120, 10]], [[5, 5], [6, 6]]]
    node, _out = _solved_node(root)
    node.open_inspector()
    root.update()
    node._grids = [{"on": True, "name": "G1", "xs": "-3000:250:4000", "ys": "-3000:250:4000", "zs": "0",
                    "frame": "points", "color": "cyan"}]
    node._redraw_image()
    root.update()
    iv = node._iv
    c = iv.canvas
    w, h = node._image_size()
    lines = [i for i in c.find_withtag("ov") if c.type(i) == "line" and c.itemcget(i, "fill") == "#00e5ff"]
    assert lines
    for i in lines:
        xy = np.array(c.coords(i)).reshape(-1, 2)
        uv = np.array([iv.to_image(x, y) for x, y in xy])
        inside = (uv[:, 0] >= -0.6) & (uv[:, 0] <= w - 0.4) & (uv[:, 1] >= -0.6) & (uv[:, 1] <= h - 0.4)
        assert np.all(inside[:-1] | inside[1:])                # no segment with both ends outside
    node.close_inspector()


def test_image_tab_show_checkboxes_hide_kinds_of_rows(root):
    from node_editor.nodes.camera_calibration2_node import row_kind
    assert row_kind({"src": "checker", "line": ""}) == "checkers"
    assert row_kind({"src": "aruco", "line": ""}) == "arucos"
    assert row_kind({"src": "feature", "line": ""}) == "features"
    assert row_kind({"src": "", "line": "L1"}) == "lines"
    assert row_kind({"line": ""}) == "points"
    node, _out = _solved_node(root)
    node.open_inspector()
    root.update()
    node.rows[0]["src"] = "checker"
    node._sheet.select([])

    def names_drawn():
        c = node._iv.canvas
        return {c.itemcget(i, "text") for i in c.find_withtag("ov") if c.type(i) == "text"}
    node._redraw_image()
    root.update()
    assert node.rows[0]["name"] in names_drawn() and node.rows[1]["name"] in names_drawn()
    node._show_cat_vars["checkers"].set(False)
    node._redraw_image()
    root.update()
    assert node.rows[0]["name"] not in names_drawn() and node.rows[1]["name"] in names_drawn()
    node._show_cat_vars["points"].set(False)
    node._redraw_image()
    root.update()
    assert node.rows[1]["name"] not in names_drawn()
    p = node.get_params()
    assert p["cameras"][0]["view"]["show"] == {"points": False, "checkers": False, "arucos": True, "features": True}
    node._show_cat_vars["points"].set(True)
    node.set_params(p)
    assert not node._show_cat_vars["points"].get()
    node.close_inspector()


def test_each_view_has_its_own_show_checkboxes(root):
    node, _out = _solved_node(root)
    node.open_inspector()
    root.update()
    node._grids = [{"on": True, "name": "G1", "xs": "0:200:1000", "ys": "0:200:800", "zs": "0",
                    "frame": "points", "color": "cyan"}]
    for view in ("image", "3d", "undistort", "matches"):
        for v in node._vshow[view].values():
            v.set(True)

    def select(title):
        for t in node._rnb.tabs():
            if node._rnb.tab(t, "text") == title:
                node._rnb.select(t)
        root.update()
    # 3D: names, rays and grids follow the 3D checkboxes only
    select("3D")
    node._update_3d()
    scene = node._v3.scene
    n_text = sum(1 for p in scene if p[0] == "text")
    n_line = sum(1 for p in scene if p[0] == "line")
    node._vshow["image"]["names"].set(False)                 # another view: no change here
    node._update_3d()
    assert sum(1 for p in node._v3.scene if p[0] == "text") == n_text
    node._vshow["3d"]["names"].set(False)
    node._vshow["3d"]["projections"].set(False)
    node._update_3d()
    assert sum(1 for p in node._v3.scene if p[0] == "text") < n_text
    assert sum(1 for p in node._v3.scene if p[0] == "line") < n_line
    node._vshow["3d"]["points"].set(False)
    node._update_3d()
    assert not any(p[0] == "dot" for p in node._v3.scene)
    # Undistort: grids and names drawn, hidden by its own checkboxes
    select("Undistort")
    node._update_undistort()
    root.update()
    c = node._und_iv.canvas
    grid = lambda: [i for i in c.find_withtag("ov") if c.type(i) == "line" and c.itemcget(i, "fill") == "#00e5ff"]
    texts = lambda: [i for i in c.find_withtag("ov") if c.type(i) == "text"]
    assert grid() and texts()
    node._vshow["undistort"]["grids"].set(False)
    node._vshow["undistort"]["names"].set(False)
    node._und_iv.render()
    assert not grid() and not texts()
    # Matches: hand-made rows, names, projections, grids
    select("Matches")
    node._match_draw()
    mc = node._det_ui["match_canvas"]
    names = {mc.itemcget(i, "text") for i in mc.find_all() if mc.type(i) == "text"}
    assert node.rows[5]["name"] in names
    assert any(mc.type(i) == "line" and mc.itemcget(i, "fill") == "#00e5ff" for i in mc.find_all())
    node._vshow["matches"]["points"].set(False)
    node._match_draw()
    names = {mc.itemcget(i, "text") for i in mc.find_all() if mc.type(i) == "text"}
    assert node.rows[5]["name"] not in names
    # saved and loaded
    p = node.get_params()
    assert p["view_show"]["matches"]["points"] is False and p["view_show"]["3d"]["names"] is False
    node._vshow["3d"]["names"].set(True)
    node.set_params(p)
    assert not node._vshow["3d"]["names"].get() and node._vshow["undistort"]["axes"].get()
    node.close_inspector()


def _write_video(path, n=20, size=(96, 64)):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size)
    for k in range(n):
        vw.write(np.full((size[1], size[0], 3), 10 * k, np.uint8))
    vw.release()


def test_open_image_takes_a_chosen_video_frame(root, monkeypatch, tmp_path):
    from node_editor import video_frame_dialog as vfd
    from node_editor.nodes import camera_calibration_node as ccn
    video = tmp_path / "clip.avi"
    _write_video(video)
    assert vfd.parse_frame_number("3*4", 20) == 12 and vfd.parse_frame_number("99", 20) == 19
    with pytest.raises(ValueError):
        vfd.parse_frame_number("abc", 20)
    # the dialog: choosing a frame shows it at once; Set returns it
    dlg = vfd.VideoFrameDialog(root, str(video), initial=0)
    dlg.var.set("7")
    dlg._on_entry()
    for _ in range(200):
        root.update()
        if dlg._shown == 7:
            break
        time.sleep(0.01)
    assert dlg._shown == 7 and abs(float(dlg._img.mean()) - 70) < 6
    dlg.scale_var.set(9)
    dlg._on_scale(None)
    for _ in range(200):
        root.update()
        if dlg._shown == 9:
            break
        time.sleep(0.01)
    dlg._set()
    assert dlg.result == 9
    # Open image... with a video: the chosen frame becomes the points image (saved, loaded again)
    node = _node(root)
    node.open_inspector()
    root.update()
    monkeypatch.setattr(node, "ask_open_filename", lambda **kw: str(video))
    seen = {}

    def fake_ask(parent, path, initial=0):
        seen["initial"] = initial
        return 5
    monkeypatch.setattr(ccn, "ask_video_frame", fake_ask)
    node._image_path = ""
    node._on_open_image()
    assert node._image_path.endswith("clip.avi::frame=5")
    assert abs(float(np.asarray(node._file_image).mean()) - 50) < 6
    p = node.get_params()
    node._file_image = None
    node.set_params(p)
    assert abs(float(np.asarray(node._file_image).mean()) - 50) < 6
    node.close_inspector()
