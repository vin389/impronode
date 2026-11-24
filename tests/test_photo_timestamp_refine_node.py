import calendar
import time
import tkinter as tk

import numpy as np
import pytest
from PIL import Image

from node_editor.nodes.photo_timestamp_refine_node import PhotoTimestampRefineNode


def write_photos(folder, n=80, T=2.002):
    """JPEGs whose EXIF says when they were taken (whole seconds + 2 digits)."""
    base = calendar.timegm((2016, 3, 1, 8, 0, 0, 0, 0, 0))
    paths = []
    for i in range(n):
        t = i * T
        whole = int(np.floor(t))
        exif = Image.Exif()
        ifd = exif.get_ifd(0x8769)
        ifd[0x9003] = time.strftime("%Y:%m:%d %H:%M:%S", time.gmtime(base + whole))
        if i % 2 == 0:
            ifd[0x9291] = f"{int((t - whole) * 100):02d}"
        ifd[0x9011] = "+08:00"
        path = folder / f"G001{i + 1:04d}.JPG"
        Image.new("RGB", (8, 8)).save(path, exif=exif.tobytes())
        paths.append(str(path))
    return paths


@pytest.fixture
def root():
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def test_node_from_files_pin_and_folder(root, tmp_path):
    paths = write_photos(tmp_path)
    node = PhotoTimestampRefineNode("ptr", tk.Canvas(root))
    out = node.compute({"files": paths})
    assert out["t_est"].shape == (80,) and out["dt_est"].shape == (79,)
    assert out["t_est"][0] == 0.0
    assert np.all(out["t_lo"] <= out["t_est"]) and np.all(out["t_est"] <= out["t_hi"])
    # outputs are relative to photo 0's *estimated* time; photo 0 truly is at
    # the origin second, so the truth in the output frame is shifted by its estimate
    true = np.arange(80) * 2.002 - node._result.tau_est[0]
    assert np.all((true >= out["t_lo"] - 1e-9) & (true <= out["t_hi"] + 1e-9))
    assert np.max(np.abs(out["t_est"] - true)) < 0.01
    assert out["t_zero_abs"].startswith("2016-03-01 08:00:00")

    # folder + pattern when the pin is not connected
    node2 = PhotoTimestampRefineNode("ptr2", tk.Canvas(root))
    node2.set_params({"folder": str(tmp_path), "pattern": "*.jpg"})
    out2 = node2.compute({})
    np.testing.assert_allclose(out2["t_est"], out["t_est"])

    # time_base from another camera, nominal_dt pin
    tb = "2016-03-01 08:00:00.000000+08:00"
    out3 = node.compute({"files": paths, "time_base": tb, "nominal_dt": 2.0})
    assert abs(out3["t_est"][0] - node._result.tau_est[0]) < 1e-6


def test_inspector_preview_apply_and_persistence(root, tmp_path):
    paths = write_photos(tmp_path)
    node = PhotoTimestampRefineNode("ptr", tk.Canvas(root))
    applied = node.compute({"files": paths})
    frame = tk.Frame(root)
    node.build_inspector(frame)
    root.update_idletasks()
    assert node._preview is not None and len(node._axes) == 2
    assert len(node._seg_tree.get_children()) >= 1

    # select a photo through a click on the plot, mark it as an outlier: preview only
    node._select(10)
    node._toggle_outlier()
    assert node._preview.flags[10] & 64
    assert not (node.compute({"files": paths})["flags"][10] & 64)

    # parameter change previews; Apply writes it to the outputs
    node._vars["nominal_dt"].set("2.0")
    node._on_params_changed()
    assert node._trial["params"]["nominal_dt"] == 2.0
    node._select(5)
    node._set_zero_selected()
    node._on_apply_clicked()
    out = node.compute({"files": paths})
    assert out["flags"][10] & 64 and out["t_est"][5] == 0.0
    assert not np.allclose(out["t_est"], applied["t_est"])

    # project round trip keeps parameters, corrections and the EXIF cache
    params = node.get_params()
    assert len(params["exif_cache"]) == 80
    node2 = PhotoTimestampRefineNode("ptr2", tk.Canvas(root))
    node2.set_params(params)
    out2 = node2.compute({"files": paths})
    np.testing.assert_allclose(out2["t_est"], out["t_est"])
    assert node2._applied == node._applied

    # exports of the applied result
    for ext in ("npz", "csv", "xlsx"):
        target = tmp_path / f"out.{ext}"
        node.ask_save_as_filename = lambda *a, _t=target, **k: str(_t)
        node._export(ext)
        assert target.exists()
    node.close_inspector()


def test_long_read_shows_progress_and_can_be_cancelled(root, tmp_path, monkeypatch):
    from node_editor import exif_time
    from node_editor.nodes import photo_timestamp_refine_node as mod

    paths = write_photos(tmp_path, n=120)
    real_read = exif_time.read_exif_time

    def slow_read(path):
        time.sleep(0.03)
        return real_read(path)
    monkeypatch.setattr(exif_time, "read_exif_time", slow_read)

    shown = []
    real_show = mod._ReadProgress._show

    def show_and_cancel(self):
        real_show(self)
        shown.append(self.win is not None)
        self.cancelled = True            # the user presses Cancel at once
    monkeypatch.setattr(mod._ReadProgress, "_show", show_and_cancel)

    canvas = tk.Canvas(root)
    node = PhotoTimestampRefineNode("ptr", canvas)
    node.build_body()
    assert node.compute({"files": paths}) == {}
    assert shown == [True]
    assert "cancelled" in canvas.itemcget(node._status_item, "text")
    n_read = len(node._exif_cache)
    assert 0 < n_read < 120                       # stopped early, kept what was read
    assert not [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]

    # the next compute continues from the cache and completes
    monkeypatch.setattr(mod._ReadProgress, "_show", real_show)
    out = node.compute({"files": paths})
    assert out["t_est"].shape == (120,) and len(node._exif_cache) == 120
    assert not [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]


def test_inspector_explains_itself(root, tmp_path):
    paths = write_photos(tmp_path, n=40)
    node = PhotoTimestampRefineNode("ptr", tk.Canvas(root))
    node.compute({"files": paths})
    frame = tk.Frame(root)
    node.build_inspector(frame)
    root.update_idletasks()

    def all_widgets(w):
        yield w
        for c in w.winfo_children():
            yield from all_widgets(c)

    missing = []
    for w in all_widgets(frame):
        cls = w.winfo_class()
        if cls in ("Button", "Entry", "TCombobox", "Checkbutton", "Listbox", "Treeview", "Labelframe") or (
                cls == "Label" and (w.cget("text").strip() or w.cget("textvariable"))):
            if cls == "Label" and w.cget("text").strip() in ("to",):
                continue
            if getattr(w, "_impronode_tooltip", None) is None:
                missing.append((cls, w.cget("text") if cls != "Treeview" else ""))
    assert not missing, missing

    node._open_help("4. READING THE PLOTS")
    txt = node._help_popup._help_text
    first = txt.get(txt.index("@0,0"), f"{txt.index('@0,0')} lineend")
    assert first.startswith("4. READING THE PLOTS")
    assert "QUICK START" in node.get_help_text() and "flags" in node.get_help_text()
    node._help_popup.destroy()
    node.close_inspector()
