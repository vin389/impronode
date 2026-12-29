"""Periodic ROI Sync node on a small synthetic photo series: a 'digit' that
changes every 60 s, photos every 2.0013 s. Reads the region like the
inspector's Read region (without the progress window), computes, applies."""

import gc
import tkinter as tk

import cv2
import numpy as np
import pytest

from node_editor import periodic_roi_sync_engine as eng
from node_editor.nodes.periodic_roi_sync_node import PeriodicRoiSyncNode


@pytest.fixture(scope="module")
def canvas():
    gc.collect()
    root = tk.Tk()
    root.withdraw()
    yield tk.Canvas(root)
    root.destroy()


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    d = tmp_path_factory.mktemp("prs")
    rng = np.random.default_rng(3)
    T, phi, n = 2.0013, 23.4, 400
    t = phi + T * np.arange(n)
    patterns = rng.integers(0, 2, (10, 4, 3)).astype(np.uint8) * 200 + 30
    for i in range(n):
        img = np.full((96, 128), 90, np.uint8)
        minute = int(t[i] // 60)
        img[32:64, 48:72] = cv2.resize(patterns[minute % 10], (24, 32), interpolation=cv2.INTER_NEAREST)
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(d / f"P{i:04d}.jpg"), img)
    return d, t


def test_node_computes_times(canvas, photos):
    folder, t = photos
    node = PeriodicRoiSyncNode("n1", canvas)
    node.build_body()
    roi = [44, 28, 76, 68]
    node.set_params({"folder": str(folder), "pattern": "*.jpg", "roi": roi, "reduce": 1,
                     "region": eng.read_region(roi), "params": {"eps": 0.0}})
    assert node.compute({}) == {}                                     # region not read yet
    files = node._file_list(node._applied)
    crops, ok, done = eng.read_crops(files, node._applied["region"], 1)
    node._crops, node._ok, node._done = crops, ok, done
    node._crop_key = eng.crop_cache_key(files, node._applied["region"], 1)
    out = node.compute({})
    assert set(out) == {"t", "t_lo", "t_hi", "signal", "changes"}
    off = np.round(np.median(t - out["t"]) / 60) * 60
    # only 13 minutes: the times are known to about a second; the truth is inside the limits
    assert np.all(t - off >= out["t_lo"] - 1e-6) and np.all(t - off <= out["t_hi"] + 1e-6)
    assert np.max(out["t_hi"] - out["t_lo"]) < 3.0
    assert np.all(out["t_lo"] <= out["t"]) and np.all(out["t"] <= out["t_hi"])
    # a reference time (e.g. EXIF, 4 s off) decides the minute
    out2 = node.compute({"t_ref": np.round(t) + 4.0})
    assert np.all(t >= out2["t_lo"] - 1e-6) and np.all(t <= out2["t_hi"] + 1e-6)
    # settings survive a save / load
    node2 = PeriodicRoiSyncNode("n2", canvas)
    node2.set_params(node.get_params())
    assert node2.get_params() == node.get_params()


def test_inspector_preview_and_apply(canvas, photos):
    folder, t = photos
    node = PeriodicRoiSyncNode("n3", canvas)
    node.build_body()
    roi = [44, 28, 76, 68]
    node.set_params({"folder": str(folder), "roi": roi, "reduce": 1, "region": eng.read_region(roi)})
    files = node._file_list(node._applied)
    node._crops, node._ok, node._done = eng.read_crops(files, node._applied["region"], 1)
    node._crop_key = eng.crop_cache_key(files, node._applied["region"], 1)
    node.open_inspector()
    try:
        assert node._preview is not None
        for i in range(len(node.TABS)):
            node._tabs.select(i)
            node._redraw(keep_view=False)
        node._select(int(node._preview.detected[0]))
        k = 50
        node._select(k)
        shown = np.floor(t[k] / 60) * 60
        node._vars["anchor_time"].set(eng.format_clock(shown)[:5])     # HH:MM as shown by the clock
        node._add_anchor()
        assert node._preview.offset_source == ["anchors"]
        node._on_apply_clicked()
        out = node.compute({})
        assert np.all(t >= out["t_lo"] - 1e-6) and np.all(t <= out["t_hi"] + 1e-6)
        assert node.get_params()["edits"]["anchors"]
    finally:
        node.close_inspector()
