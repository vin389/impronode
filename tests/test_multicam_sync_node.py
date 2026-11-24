import tkinter as tk

import numpy as np
import pytest

from node_editor.nodes.multicam_sync_node import INVALID_BG, MultiCamSyncNode, _new_camera, read_camera_params
from synth_multicam import make_camera


@pytest.fixture
def root():
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def _track_of(cam):
    """A synthetic CameraSeries as a Mesh Template Track result (2 x 2 mesh)."""
    S = cam.points.shape[0]
    return {"points": cam.points.reshape(S, 2, 2, 2), "status": np.ones((S, 2, 2), np.uint8),
            "confidence": np.ones((S, 2, 2)), "filled": np.ones(S, bool), "start": 1, "end": S, "ref": 1,
            "mesh": (2, 2, 0.0, 0.0, 100.0, 100.0), "n_done": S}


def _node_with_cameras(root):
    canvas = tk.Canvas(root)
    node = MultiCamSyncNode("n1", canvas)
    node.build_body()
    cams = [make_camera("A", 3.0, 2.0, rate_err=0.001, jitter=0.03, seed=1)[0],
            make_camera("B", -11.3, 1.0, jitter=0.1, seed=2)[0]]
    for c, (cam, interval) in enumerate(zip(cams, ("2 s", "1"))):
        d = _new_camera(c)
        d.update(name=cam.name, interval=interval)
        node._cams.append(d)
        node._tracks[c] = _track_of(cam)
    return node


def _wait_idle(root, node, timeout=60.0):
    """Pump Tk until the node's background jobs (preview, task, tracking) end."""
    import time
    t_end = time.time() + timeout
    while (node._task is not None or node._preview_job is not None or node._runs or node._run_queue
           or node._after_id is not None) and time.time() < t_end:
        root.update()
        time.sleep(0.02)
    root.update()


def test_preview_apply_outputs_and_roundtrip(root, tmp_path):
    node = _node_with_cameras(root)
    assert node.compute({}) == {}                       # nothing applied yet
    node.open_inspector()
    root.update()
    node._recompute_and_redraw()
    _wait_idle(root, node)
    assert node._coarse is not None and node._coarse.ref == 0
    assert node._preview_error == ""

    node._settings["fine_method"] = "correlation"
    node._on_run_fine()
    _wait_idle(root, node)
    assert 1 in node._fine
    version = node._coarse_version
    node._on_apply()
    _wait_idle(root, node)
    assert node._coarse_version == version              # same inputs: the fine shift stays current
    assert node._fine_of(1) is not None
    out = node.compute({})
    ts = out["timestamps"]
    assert ts.shape == (2, 420)
    assert ts[0, 0] == pytest.approx(0.0)              # time-zero frame = camera 1, frame 1
    assert out["names"] == "A\nB"
    assert out["intervals"] == pytest.approx([2.0, 1.0])
    assert list(out["frame_counts"]) == [210, 420]
    assert set(np.unique(out["active"][:, :210])) <= {0, 1}
    assert np.all(out["active"][0, 210:] == -1)       # beyond camera A's last frame
    assert np.all(np.isnan(ts[0, 210:]))
    assert np.all(np.diff(ts[1]) > 0) and np.all(np.diff(ts[0, :210]) > 0)

    for ext in ("npz", "csv", "xlsx"):
        p = str(tmp_path / f"out.{ext}")
        from node_editor.nodes.multicam_sync_node import export_result
        export_result(node._applied, p)
    with np.load(str(tmp_path / "out.npz")) as z:
        assert np.allclose(z["t_cam2"], ts[1])

    params = node.get_params()
    node.close_inspector()
    other = MultiCamSyncNode("n2", tk.Canvas(root))
    other.build_body()
    other.set_params(params)
    assert [c["name"] for c in other._cams] == ["A", "B"]
    assert np.allclose(other._tracks[1]["points"], node._tracks[1]["points"], equal_nan=True)
    assert np.allclose(other.compute({})["timestamps"], ts, equal_nan=True)


def test_interval_entry_turns_red_when_invalid(root):
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    var = node._vars["cam_interval"]
    var.set("(90000-30000)/(2000-1000+1) fps")
    assert node._cams[0]["interval"].startswith("(90000")
    assert node._interval(0) == pytest.approx(1001 / 60000)
    var.set("2 minutes")
    entry = [w for w in _all_widgets(node._inspector_win)
             if isinstance(w, tk.Entry) and str(w.cget("textvariable")) == str(var)][0]
    assert entry.cget("bg") == INVALID_BG
    labels = [w.cget("text") for w in _all_widgets(node._inspector_win) if isinstance(w, tk.Label)]
    assert "invalid" in labels
    var.set("")
    assert entry.cget("bg") != INVALID_BG
    assert "---" in [w.cget("text") for w in _all_widgets(node._inspector_win) if isinstance(w, tk.Label)]
    node.close_inspector()


def test_manual_links_text_and_zero_frame(root):
    node = _node_with_cameras(root)
    node._cams[0]["links"] = "1:1, 2:2"
    node._settings["zero_cam"] = 1
    node._settings["zero_frame"] = "11"
    node._recompute()
    assert node._coarse.ref == 1
    assert node._coarse.cams[1].t_all[10] == 0.0
    assert node._coarse.cams[0].links == [(0, 0), (1, 1)]
    assert MultiCamSyncNode._parse_links("3:4") == [(2, 3)]
    with pytest.raises(ValueError):
        MultiCamSyncNode._parse_links("3-4")


def test_read_camera_params_npz(tmp_path):
    p = str(tmp_path / "cam.npz")
    np.savez(p, camera_matrix=np.eye(3), dist_coeffs=np.zeros(5), rvec=np.ones(3), tvec=np.zeros(3))
    vals = read_camera_params(p)
    assert set(vals) == {"cmat", "dist", "rvec", "tvec"}
    assert vals["cmat"].shape == (9,)


def _all_widgets(w):
    out, stack = [], [w]
    while stack:
        x = stack.pop()
        out.append(x)
        stack.extend(x.winfo_children())
    return out


def _write_sequence(folder, t_frames, scale, seed):
    """Image files of a random texture moved sideways by the protocol."""
    import cv2
    from synth_multicam import protocol
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (260, 360)).astype(np.float32), (0, 0), 2.0)
    folder.mkdir()
    paths = []
    for k, t in enumerate(t_frames):
        dx = scale * protocol(np.array([t]))[0]
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        img = cv2.warpAffine(tex, M, (360, 260), borderMode=cv2.BORDER_REFLECT)[30:230, 30:330]
        p = str(folder / f"img_{k:04d}.png")
        cv2.imwrite(p, np.clip(img, 0, 255).astype(np.uint8))
        paths.append(p)
    return paths


def test_tracking_integration_with_image_files(root, tmp_path):
    """Real files, the real tracker: two cameras 7.5 s apart (1 s / 2 s)."""
    ta = 2.0 + np.arange(400) * 1.0
    tb = 9.5 + np.arange(200) * 2.0
    pa = _write_sequence(tmp_path / "a", ta, 3.0, 1)
    pb = _write_sequence(tmp_path / "b", tb, -2.0, 2)
    node = MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    node._add_camera(pa)
    node._add_camera(pb)
    for c, iv in ((0, "1 s"), (1, "2")):
        node._cams[c]["interval"] = iv
        node._cams[c]["track"].update(cells="2 2", tl="80 60", lr="220 140")
    node._settings["signal"]["component"] = "u"
    node._settings["track_parallel"] = "2"
    node._start_tracking([0, 1])
    assert set(node._runs) == {0, 1}                     # both cameras at once
    _wait_idle(root, node, timeout=120)
    assert set(node._tracks) == {0, 1}
    assert "Finished" in node._last_details
    node._recompute()
    assert node._preview_error == ""
    r = node._coarse
    assert r.cams[1].sign == -1                          # camera B sees the motion mirrored
    assert len(r.cams[1].links) == 4                     # all four loading blocks linked
    # camera B's frame k is at 9.5 + 2k s, camera A's frame 0 (time zero) at 2.0 s
    err = np.abs(r.cams[1].t_all - (tb - 2.0))[node._sigs[1].active]
    assert np.median(err) < 0.5 * 2.0
    node.close_inspector()


def test_export_cancel_keeps_existing_file(root, tmp_path):
    from node_editor.nodes.multicam_sync_node import Cancelled, export_result
    node = _node_with_cameras(root)
    node._recompute()
    a = node._build_result()
    p = tmp_path / "out.csv"
    p.write_text("old")
    with pytest.raises(Cancelled):
        export_result(a, str(p), progress=lambda d, n: d < 500)
    assert p.read_text() == "old"                       # untouched, no temporary file left
    assert [f.name for f in tmp_path.iterdir()] == ["out.csv"]
    seen = []
    export_result(a, str(p), progress=lambda d, n: seen.append((d, n)) or True)
    assert seen[-1] == (630, 630) and p.read_text().startswith("camera,")


def test_task_dialog_after_half_a_second_and_cancel(root):
    import time
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    done = []

    def work(task):
        for i in range(200):
            task.progress(i, 200, "Working")
            task.check()
            time.sleep(0.01)
        return "result"
    node._run_task("Slow job", work, done.append)
    assert node._task_dlg is None                        # not shown before 0.5 s
    t_end = time.time() + 1.0
    while time.time() < t_end:
        root.update()
        time.sleep(0.02)
    dlg = node._task_dlg
    assert dlg is not None and "/200 (" in dlg["count"].cget("text")
    dlg["btn"].invoke()
    _wait_idle(root, node)
    assert done == [] and node._task is None and node._task_dlg is None

    node._run_task("Fast job", lambda task: 42, done.append)
    _wait_idle(root, node)
    assert done == [42] and node._task_dlg is None      # fast: no dialog at all
    node.close_inspector()


def _image_folder(tmp_path, n=3, size=(300, 200)):
    import cv2
    folder = tmp_path / "imgs"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for k in range(n):
        cv2.imwrite(str(folder / f"f{k:03d}.png"), rng.integers(0, 255, (size[1], size[0]), dtype=np.uint8))
    return str(folder)


def test_camera_label_auto_template_zoom_and_tlbr_drag(root, tmp_path):
    from types import SimpleNamespace as E
    node = MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    node._add_camera([_image_folder(tmp_path)])
    node._cams[0]["name"] = "GoPro1"
    node._refresh_camera_list()
    assert node._cam_combo.cget("values")[0] == "GoPro1 (300 x 200, 3 frames)"

    node._views.select(node._view_frames["image"])
    root.update()
    node._vars["trk_cells"].set("2 4")
    node._vars["trk_tl"].set("20 10")
    node._vars["trk_lr"].set("220 110")
    assert (node._vars["trk_tmpl_w"].get(), node._vars["trk_tmpl_h"].get()) == ("50", "50")
    node._vars["trk_cells"].set("2 2")
    assert node._cams[0]["track"]["tmpl_w"] == "100"     # follows the mesh
    node._redraw_image()
    rects = [i for i in node._img_canvas.find_withtag("mesh") if node._img_canvas.type(i) == "rectangle"]
    assert len(rects) == 2 * 2 + 1                       # every template + the region

    ox, oy, s = node._img_geom
    node._on_img_wheel(E(x=ox + 100 * s, y=oy + 50 * s, delta=120, num=None))
    ox2, oy2, s2 = node._img_geom
    assert s2 == pytest.approx(1.25 * s)
    assert ((ox + 100 * s) - ox2) / s2 == pytest.approx(100)        # image point under the cursor stays
    node._on_img_press(E(x=10, y=10))                    # pan mode: drag moves the image
    node._on_img_drag(E(x=40, y=30))
    node._on_img_release(E(x=40, y=30))
    assert node._img_geom[:2] == pytest.approx((ox2 + 30, oy2 + 20))

    node._toggle_tlbr_mode()
    assert node._img_mode == "tlbr" and node._img_canvas.cget("cursor") == "crosshair"
    ox, oy, s = node._img_geom
    scr = lambda u, v: E(x=ox + u * s, y=oy + v * s)
    assert node._corner_at(scr(220, 110)) == "br"
    node._on_img_press(scr(220, 110))                    # move the BR corner only
    node._on_img_drag(scr(260, 150))
    node._on_img_release(scr(260, 150))
    assert node._vars["trk_tl"].get() == "20 10" and node._vars["trk_lr"].get() == "260 150"
    node._on_img_press(scr(100, 100))                    # a new rectangle from a free spot
    node._on_img_release(scr(50, 60))
    assert (node._vars["trk_tl"].get(), node._vars["trk_lr"].get()) == ("50 60", "100 100")
    node._toggle_tlbr_mode()
    assert node._img_mode == "pan"
    node.close_inspector()


def test_every_control_and_label_has_a_tooltip_and_they_can_be_switched_off(root, tmp_path, monkeypatch):
    from node_editor import tooltip
    monkeypatch.setattr(tooltip, "_SETTINGS", tmp_path / "settings.json")      # not the user's own file
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    node._recompute()
    node._redraw_all()
    root.update()
    inter = {"Button", "Checkbutton", "Radiobutton", "Entry", "TCombobox", "Text", "Treeview", "TProgressbar"}
    missing = []
    for w in _all_widgets(node._inspector_win):
        cls = w.winfo_class()
        text = str(w.cget("text")).strip() if "text" in w.keys() else ""
        if (cls in inter or (cls == "Label" and text)) and getattr(w, "_impronode_tooltip", None) is None:
            missing.append(f"{cls} {text!r}")
    assert missing == []
    label = [w for w in _all_widgets(node._inspector_win)
             if w.winfo_class() == "Label" and w.cget("text") == "Cameras at once:"][0]
    assert "AT THE SAME TIME" in label._impronode_tooltip.text      # the words explain, not only the box
    box = [w for w in _all_widgets(node._inspector_win)
           if w.winfo_class() == "Checkbutton" and w.cget("text") == "tooltips"][0]
    before = tooltip.tooltips_enabled()
    try:
        tooltip.set_tooltips_enabled(True)
        box.invoke()
        assert tooltip.tooltips_enabled() is False
        box.invoke()
        assert tooltip.tooltips_enabled() is True
    finally:
        tooltip.set_tooltips_enabled(before)
    node.close_inspector()


def test_run_all_always_says_why_nothing_starts(root, tmp_path, monkeypatch):
    from node_editor.nodes import multicam_sync_node as mod
    said = []
    monkeypatch.setattr(mod.messagebox, "showwarning", lambda *a, **k: said.append(("warn", a[1])))
    monkeypatch.setattr(mod.messagebox, "showinfo", lambda *a, **k: said.append(("info", a[1])))
    monkeypatch.setattr(mod.messagebox, "askyesno", lambda *a, **k: said.append(("ask", a[1])) or False)
    node = MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    node._run_all()
    assert said[-1][0] == "warn" and "No camera" in said[-1][1]
    node._add_camera([_image_folder(tmp_path)])
    (tmp_path / "second").mkdir()
    node._add_camera([_image_folder(tmp_path / "second")])
    node._run_all()                                  # no mesh region yet: ONE message naming both cameras
    assert said[-1][0] == "warn" and "Camera 1" in said[-1][1] and "Camera 2" in said[-1][1]
    assert "Drag TL/BR" in said[-1][1] and not node._runs
    for c in (0, 1):                                 # complete results for both
        node._tracks[c] = {"points": np.zeros((3, 1, 1, 2)), "status": np.ones((3, 1, 1), np.uint8),
                           "confidence": np.ones((3, 1, 1)), "filled": np.ones(3, bool), "start": 1, "end": 3,
                           "ref": 1, "mesh": (1, 1, 0.0, 0.0, 10.0, 10.0)}
    node._run_all()
    assert said[-1][0] == "info" and "nothing to do" in said[-1][1]
    node._tracks[1]["filled"][2] = False             # an unfinished one is offered for Resume
    node._run_all()
    assert said[-1][0] == "ask" and "Camera 2 (2/3 frames)" in said[-1][1]
    node.close_inspector()


def test_choose_templates_for_the_sync_signal_in_the_image(root, tmp_path):
    from types import SimpleNamespace as E
    CTRL, SHIFT = 0x0004, 0x0001
    node = MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    node._add_camera([_image_folder(tmp_path)])
    node._views.select(node._view_frames["image"])
    root.update()
    node._vars["trk_cells"].set("2 3")
    node._vars["trk_tl"].set("30 20")
    node._vars["trk_lr"].set("270 180")              # cells 80 x 80, templates 80 x 80
    node._redraw_image()
    ox, oy, s = node._img_geom
    scr = lambda u, v, state=0: E(x=ox + u * s, y=oy + v * s, state=state)

    node._on_img_press(scr(70, 60, CTRL))            # Ctrl+click on template (1,1)
    node._on_img_release(scr(70, 60, CTRL))
    assert node._signal_sel(0) == {0}
    assert node._vars["sig_cells"].get() == "1,1"
    node._on_img_press(scr(150, 140, CTRL))          # Ctrl+drag over (2,2) and (2,3)
    node._on_img_drag(scr(240, 150, CTRL))
    node._on_img_release(scr(240, 150, CTRL))
    assert node._signal_sel(0) == {0, 4, 5}
    node._on_img_press(scr(200, 150, CTRL | SHIFT))  # Ctrl+Shift+drag removes (2,3)
    node._on_img_release(scr(260, 170, CTRL | SHIFT))
    assert node._signal_sel(0) == {0, 4}
    node._on_img_press(scr(70, 60, CTRL))            # Ctrl+click again: (1,1) off
    node._on_img_release(scr(70, 60, CTRL))
    assert node._signal_sel(0) == {4}
    chosen = [i for i in node._img_canvas.find_withtag("chosen")]
    assert len(chosen) == 1 and node._img_canvas.itemcget(chosen[0], "outline") == "#ff9800"
    assert "1 of 6 templates" in node._img_hint.cget("text")

    node._vars["sig_cells"].set("1,2 2,1")           # the text box is the same choice
    assert node._signal_sel(0) == {1, 3}
    node._vars["sig_cells"].set("9,9")               # invalid: red, the last valid choice stays
    assert node._signal_sel(0) == {1, 3}

    # the series uses exactly those points; a plain click (no Ctrl) only pans
    node._tracks[0] = {"points": np.zeros((6, 2, 3, 2)), "status": np.ones((6, 2, 3), np.uint8),
                       "confidence": np.ones((6, 2, 3)), "filled": np.ones(6, bool), "start": 1, "end": 6,
                       "ref": 1, "mesh": (2, 3, 30.0, 20.0, 270.0, 180.0)}
    node._cams[0]["interval"] = "1"
    assert list(node._series_of(0).signal_points) == [1, 3]
    params = node.get_params()
    node._use_all_templates()
    assert node._series_of(0).signal_points is None and node._signal_sel(0) == set()
    node.close_inspector()
    other = MultiCamSyncNode("n2", tk.Canvas(root))
    other.build_body()
    other.set_params(params)                         # saved with the project
    assert list(other._series_of(0).signal_points) == [1, 3]
    other._cams[0]["track"]["cells"] = "3 3"         # another mesh size: the choice does not apply
    assert other._signal_sel(0) == set()


def test_add_folder_names_the_camera_after_the_folder(root, tmp_path, monkeypatch):
    import os
    import shutil
    node = MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    src = _image_folder(tmp_path)                    # tmp_path/imgs
    for name in ("GoPro1", "DCIM_a/100GOPRO", "DCIM_b/100GOPRO"):
        shutil.copytree(src, tmp_path / name)
    picks = [str(tmp_path / "GoPro1") + os.sep,      # a trailing separator from the dialog
             str(tmp_path / "DCIM_a" / "100GOPRO"), str(tmp_path / "DCIM_b" / "100GOPRO")]
    monkeypatch.setattr(node, "ask_directory", lambda **k: picks.pop(0))
    for _ in range(3):
        node._add_folder()
    assert [node._cam_name(c) for c in range(3)] == ["GoPro1", "100GOPRO", "100GOPRO (2)"]
    assert node._vars["cam_name"].get() == "100GOPRO (2)"   # the Name box shows it
    node._add_camera([src])                          # other ways of adding keep the default name
    assert node._cam_name(3) == "Camera 4"
    node.close_inspector()


def test_setting_tooltips_give_a_recommendation_and_both_risks(root):
    from node_editor.nodes.multicam_sync_node import _TIPS
    on_off = {"method", "subpixel", "update_template"}         # choices, not sizes: no "too small / large"
    for key, text in _TIPS.items():
        assert "\nRecommended:" in text, key
        if key not in on_off and key != "fine_model":
            assert "\nToo small" in text and "\nToo large" in text, key
            assert text.index("Recommended:") < text.index("Too small") < text.index("Too large"), key
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    widgets = _all_widgets(node._inspector_win)
    label = [w for w in widgets if w.winfo_class() == "Label" and w.cget("text") == "Spike window:"][0]
    tip = label._impronode_tooltip.text
    assert "2 x (frames of the longest spike) + 1" in tip and "half a loading cycle" in tip
    entry = [w for w in label.master.winfo_children() if w.winfo_class() == "Entry"][0]
    assert entry._impronode_tooltip.text == tip
    node.close_inspector()


def _node_with_image_cameras(root, tmp_path):
    """_node_with_cameras, but every camera is a folder of (dummy) image files."""
    node = _node_with_cameras(root)
    for c, cam in enumerate(node._cams):
        folder = tmp_path / cam["name"]
        folder.mkdir(parents=True)
        n = node._tracks[c]["points"].shape[0]
        for k in range(n):
            (folder / f"IMG_{k:04d}.jpg").write_bytes(b"x")
        cam["paths"] = [str(folder)]
    return node


def test_block_files_list_copy_and_move(root, tmp_path, monkeypatch):
    import os
    from node_editor.nodes import multicam_sync_node as mod
    said = []
    monkeypatch.setattr(mod.messagebox, "showinfo", lambda *a, **k: said.append(a[1]))
    monkeypatch.setattr(mod.messagebox, "askokcancel", lambda *a, **k: True)
    node = _node_with_image_cameras(root, tmp_path / "src")
    node.open_inspector()
    root.update()
    node._recompute()
    node._redraw_all()
    sa, sb = node._sigs
    assert len(sa.blocks) == 4 and len(node._coarse.cams[1].links) == 4

    # Selected camera (A), blocks 1 and 3, 2 extra frames
    node._vars["blk_text"].set("1 3")
    node._vars["blk_margin"].set("2")
    sel, notes = node._blk_selection()
    frames, blocks = sel[0]
    assert blocks == [1, 3] and notes == []
    fa = node._series[0].frames
    assert frames[0] == fa[sa.blocks[0][0]] - 2 and frames[-1] == fa[sa.blocks[2][1]] + 2
    assert "blocks 1 3 ->" in node._info_vars["blk_info"].get()

    # a. file list
    lst = tmp_path / "a.txt"
    monkeypatch.setattr(node, "ask_save_as_filename", lambda *a, **k: str(lst))
    node._blk_save_list()
    lines = lst.read_text(encoding="utf-8").split()
    assert len(lines) == len(frames) and lines[0] == os.path.abspath(node._paths(0)[frames[0]])

    # All cameras, reference block 2: camera B takes its linked block, the same part of the test
    node._vars["blk_scope"].set("all")
    node._set_blk("blk_scope", "all")
    node._vars["blk_text"].set("2")
    sel, notes = node._blk_selection()
    (fa2, ba), (fb2, bb) = sel[0], sel[1]
    ta = node._final_times(0)[fa2]
    tb = node._final_times(1)[fb2]
    assert ba == [2] and len(bb) == 1
    assert abs(ta[0] - tb[0]) < 6 and abs(ta[-1] - tb[-1]) < 6       # same stretch of time (+- margin)

    # d. copy (two cameras -> one subfolder each)
    dest = tmp_path / "copy"
    monkeypatch.setattr(node, "ask_directory", lambda *a, **k: str(dest))
    node._blk_copy_or_move("copy")
    _wait_idle(root, node)
    assert len(os.listdir(dest / "A")) == len(fa2) and len(os.listdir(dest / "B")) == len(fb2)
    assert os.path.exists(node._paths(0)[fa2[0]])                    # copies: originals stay

    # b. keep the block files, move the others (camera A only)
    node._vars["blk_scope"].set("selected")
    node._set_blk("blk_scope", "selected")
    node._on_camera_selected(0)
    before = node._paths(0)
    n = len(before)
    keep, _b = node._blk_selection()[0][0]
    out = tmp_path / "others"
    monkeypatch.setattr(node, "ask_directory", lambda *a, **k: str(out))
    node._blk_copy_or_move("move_others")
    _wait_idle(root, node)
    assert len(os.listdir(tmp_path / "src" / "A")) == len(keep)       # only the block files stay
    assert len(os.listdir(out)) == n - len(keep)
    after = node._paths(0)
    assert len(after) == n and [os.path.basename(p) for p in after] == [os.path.basename(p) for p in before]
    assert all(os.path.exists(p) for p in after)                      # every frame found where it is now
    assert node._series_of(0) is not None                             # the tracking result still fits
    node.close_inspector()


def test_block_links_in_use_are_shown_and_can_be_edited(root):
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    node._recompute()
    node._redraw_all()
    node._on_camera_selected(1)
    assert node._vars["auto_links"].get() == "in use (automatic): 1:1, 2:2, 3:3, 4:4"
    node._copy_links_to_box()
    assert node._vars["cam_links"].get() == "1:1, 2:2, 3:3, 4:4"
    node._vars["cam_links"].set("1:1, 2:2, 3:3")
    node._recompute()
    node._update_coarse_texts()
    assert node._vars["auto_links"].get() == "in use (typed): 1:1, 2:2, 3:3"
    node._on_camera_selected(0)
    assert "reference camera" in node._vars["auto_links"].get()
    node.close_inspector()


def test_blocks_typed_or_dragged_by_hand_and_markers(root):
    from types import SimpleNamespace as E
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    node._recompute()
    node._redraw_all()
    node._on_camera_selected(1)
    auto = node._blocks_in_use(1)
    assert node._vars["blocks_in_use"].get() == f"in use (automatic): {auto}"
    node._blocks_to_box()                                     # 'Edit these'
    assert node._vars["cam_blocks"].get() == auto
    node._vars["cam_blocks"].set("30-80, 150-200")
    node._recompute()
    node._update_blocks_in_use()
    e = node._eng_cams.index(1)
    assert node._sigs[e].blocks == [(29, 79), (149, 199)]
    assert node._vars["blocks_in_use"].get() == "in use (typed): 30-80, 150-200"
    node._vars["cam_blocks"].set("80-30")                     # malformed: red, the last valid blocks stay
    assert node._cams[1]["blocks"] == "30-80, 150-200"

    # drag the end of B1 of camera B from frame 80 to about frame 95 in the motion plot
    node._vars["x_mode"].set("Frame index")
    node._vars["edit_blocks"].set(True)
    node._vars["show_markers"].set(True)
    node._redraw_motion(keep_view=False)
    fig, mpl = node._mpl["motion"]
    mpl.draw()
    ax = [a for a in fig.axes if getattr(a, "_cam", None) == 1][0]
    assert any(line.get_marker() == "o" for line in ax.get_lines())          # markers on the curve
    px, py = ax.transData.transform((80, 0))
    press = E(inaxes=ax, x=px, y=py, xdata=80.0, ydata=0.0, button=1, dblclick=False, key=None)
    node._on_press("motion", press)
    assert node._nav["motion"].get("edge") is not None                      # grabbed the edge, no pan
    node._on_drag("motion", E(inaxes=ax, x=px + 30, y=py, xdata=95.3, ydata=0.0, button=1, key=None))
    node._on_release("motion", E(inaxes=ax, x=px + 30, y=py, xdata=95.3, ydata=0.0, button=1, key=None))
    assert node._cams[1]["blocks"] == "30-95, 150-200"
    assert node._vars["cam_blocks"].get() == "30-95, 150-200"
    node._blocks_auto()                                        # 'Automatic'
    node._recompute()
    assert node._cams[1]["blocks"] == "" and node._blocks_in_use(1) == auto
    node.close_inspector()


def test_peak_anchors_table_switching_and_ctrl_click_links(root):
    from types import SimpleNamespace as E
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    node._recompute()
    node._redraw_all()
    cs = node._coarse.cams[1]
    assert "peak" in cs.anchor_src and "window" in cs.anchor_src          # default: windows + peaks
    assert "peak" in node._info_vars["coarse_info"].get()

    # Anchors from: only peaks
    node._vars["src_windows"].set(False)
    node._set_anchor_sources()
    assert node._settings["anchor_sources"] == ["peaks"]
    node._recompute()
    assert set(node._coarse.cams[1].anchor_src) == {"peak"}

    # switch a peak anchor off in the table (camera B selected), then all on again
    node._on_camera_selected(1)
    node._update_coarse_texts()
    tree = node._trees["anchors"]
    first = tree.get_children()[0]
    tree.selection_set(first)
    node._toggle_anchors()
    assert node._cams[1]["anchors_off"] == [first]
    node._recompute()
    node._update_coarse_texts()
    assert tree.set(first, "used") == "OFF"
    node._anchors_all_on()
    assert node._cams[1]["anchors_off"] == []

    # Ctrl+click a peak of camera B, then a reference peak -> a typed peak link
    node._recompute()
    node._vars["x_mode"].set("Common time (coarse)")
    node._redraw_motion(keep_view=False)
    fig, mpl = node._mpl["motion"]
    mpl.draw()
    ax_b = [a for a in fig.axes if getattr(a, "_cam", None) == 1][0]
    ax_a = [a for a in fig.axes if getattr(a, "_cam", None) == 0][0]
    xb, yb, _c, b, k = ax_b._peaks[0]
    xa, ya, _c2, ba, ka = ax_a._peaks[1]
    for ax, (xv, yv) in ((ax_b, (xb, yb)), (ax_a, (xa, ya))):
        px, py = ax.transData.transform((xv, yv))
        node._on_press("motion", E(inaxes=ax, x=px + 2, y=py, xdata=xv, ydata=yv, button=1, dblclick=False,
                                   key="control"))
    want = f"{b + 1}.{k + 1}:{ba + 1}.{ka + 1}"
    assert node._cams[1]["peak_links"] == want and node._vars["cam_peak_links"].get() == want
    node._recompute()
    man = node._coarse.cams[1]
    i = man.anchor_id.index(f"m{b + 1}.{k + 1}")
    assert man.anchor_src[i] == "manual" and man.anchor_used[i]
    node._vars["cam_peak_links"].set("2.x:1")                              # malformed: red, ignored
    node._vars["cam_peak_links"].set("")
    node._recompute()
    assert "manual" not in node._coarse.cams[1].anchor_src
    node.close_inspector()


def test_shift_drag_adds_a_block_and_shift_click_removes_it(root, monkeypatch):
    from types import SimpleNamespace as E
    from node_editor.nodes import multicam_sync_node as mod
    asked = []
    monkeypatch.setattr(mod.messagebox, "askyesno", lambda *a, **k: asked.append(a[1]) or True)
    node = _node_with_cameras(root)
    node.open_inspector()
    root.update()
    node._cams[1]["blocks"] = "30-80, 150-200"
    node._recompute()
    node._redraw_all()
    node._vars["x_mode"].set("Frame index")
    node._vars["edit_blocks"].set(True)
    node._redraw_motion(keep_view=False)
    fig, mpl = node._mpl["motion"]
    mpl.draw()
    ax = [a for a in fig.axes if getattr(a, "_cam", None) == 1][0]

    def ev(xv, key="shift"):
        px, py = ax.transData.transform((xv, 0))
        return E(inaxes=ax, x=px, y=py, xdata=float(xv), ydata=0.0, button=1, dblclick=False, key=key)
    node._on_press("motion", ev(100))                        # Shift+drag from frame 100 to 120: a new block
    node._on_drag("motion", ev(120))
    node._on_release("motion", ev(120))
    assert node._cams[1]["blocks"] == "30-80, 100-120, 150-200"
    node._recompute()
    node._redraw_motion()
    mpl.draw()
    ax = [a for a in fig.axes if getattr(a, "_cam", None) == 1][0]
    node._on_press("motion", ev(115))                        # overlaps B3: merged into one block
    node._on_drag("motion", ev(160))
    node._on_release("motion", ev(160))
    assert node._cams[1]["blocks"] == "30-80, 100-200"
    node._recompute()
    node._redraw_motion()
    mpl.draw()
    ax = [a for a in fig.axes if getattr(a, "_cam", None) == 1][0]
    node._on_press("motion", ev(50))                         # Shift+click inside B1: removed (asked first)
    node._on_release("motion", ev(50))
    assert "Remove block B1 (frames 30-80)" in asked[-1]
    assert node._cams[1]["blocks"] == "100-200"
    node._on_press("motion", ev(50, key=None))               # without Shift: an ordinary click (no change)
    node._on_release("motion", ev(50, key=None))
    assert node._cams[1]["blocks"] == "100-200"
    node.close_inspector()


def test_markers_tab_regions_signals_pins_and_roundtrip(root, tmp_path):
    """Markers: draw a region in each camera, compute, events on the pins,
    the plot and the check, saved with the project."""
    import cv2
    from node_editor import project_data
    from test_marker_engine import LAMP, _frames, _write
    node = _node_with_cameras(root)                   # two cameras with synthetic tracks
    for c in range(2):
        node._cams[c]["paths"] = _write(tmp_path, _frames(n=40, seed=c + 1), name=f"cam{c}")
    node.open_inspector()
    root.update()
    node._left_nb.select(5)                            # Markers tab -> Markers plot
    root.update()
    assert node._views.select() == str(node._view_frames["markers"])
    # draw a region with the mouse in camera 0's image
    node._mk_set_mode("mk_region")
    root.update()
    node._img_view = (0.0, 0.0, 1.0)                   # 1 screen px = 1 image px
    node._redraw_image(reload=True)

    class Ev:
        def __init__(self, x, y):
            self.x, self.y, self.state = x, y, 0
    node._on_img_press(Ev(LAMP[0], LAMP[1]))
    node._on_img_drag(Ev(LAMP[2], LAMP[3]))
    node._on_img_release(Ev(LAMP[2], LAMP[3]))
    regs = node._cams[0]["markers"]
    assert len(regs) == 1 and regs[0]["box"] == list(map(float, LAMP)) and node._img_mode == "pan"
    node._vars["mk_group"].set("flash")
    node._vars["mk_measure"].set("brightness (mean grey)")
    node._mk_edit()
    assert regs[0]["group"] == "flash" and regs[0]["measure"] == "brightness"
    node._cams[1]["markers"] = [dict(regs[0])]
    node._mk_compute([0, 1])
    _wait_idle(root, node)
    assert node._mk_result(0) is not None and node._mk_result(1) is not None
    out = node.compute({})
    ev = out["marker_events"]
    assert out["marker_signals"][0].shape == (40, 1) and ev.shape[1] == 5
    assert sorted(ev[ev[:, 0] == 0, 3].astype(int).tolist()) == [10, 14, 30, 34]
    assert np.all(np.isnan(ev[:, 4]))                  # no Apply yet: no common time
    assert out["marker_names"].splitlines()[0] == "groups: flash"
    node._recompute()
    node._redraw_all()
    root.update()
    assert len(node._mpl["markers"][0].axes) == 2
    assert "flash" in node._info_vars["mk_check"].get()
    node._vars["mk_blur"].set("2")                     # another blur: the signals are out of date
    assert node._mk_result(0) is None and "OUT OF DATE" in node._info_vars["mk_status"].get()
    node._vars["mk_blur"].set("1")
    assert node._mk_result(0) is not None
    project_data.begin_save()
    params = node.get_params()
    project_data.begin_load(project_data.end_save())
    other = MultiCamSyncNode("n2", tk.Canvas(root))
    other.set_params(params)
    project_data.end_load()
    assert other._mk_result(0) is not None and other._cams[0]["markers"][0]["group"] == "flash"
    node.close_inspector()
