"""The view nodes on a small synthetic wall: pictures, statistics, video, inspector."""
import tkinter as tk

import cv2
import numpy as np
import pytest

from node_editor import field_render as fr
from node_editor import surface_field_engine as sf
from node_editor.nodes.point_mapping_view_node import PointMappingViewNode
from node_editor.nodes.surface_fields_node import SurfaceFieldsNode
from node_editor.nodes.tracking_error_node import TrackingErrorNode
from node_editor.nodes.triangulation_error_node import TriangulationErrorNode
from test_surface_field_engine import SHAPE, cameras, mesh

S = 6


@pytest.fixture(scope="module")
def root():
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("photos")
    cam = cameras()
    cams, X = sf.cams_of(cam), mesh()
    rng = np.random.default_rng(0)
    pts = np.stack([sf.project_all(cams, X + [2.0 * k, 0, 0]) for k in range(S)]) + rng.normal(0, .1, (S, 4, len(X), 2))
    pts[0, 2] = np.nan                                                     # camera 3 has no photo at the first time
    f = str(d / "p.jpg")
    fr.save_png(f, np.full((3000, 4000, 3), 90, np.uint8))
    p0 = sf.project_all(cams, X)
    tc = [dict(files=[f] * S, frames=np.arange(S), ref_file=f, pts=pts[:, c], cc=np.full((S, len(X)), .9),
               status=np.isfinite(pts[:, c, :, 0]).astype(np.int8), done=S) for c in range(4)]
    ts = dict(names=list("abcd"), set_sizes=[len(X)], grid_shapes=[SHAPE], p0=p0, cams=tc, corrected=False,
              motion=[None] * 4)
    return dict(cam_params=cam, img_pts_1=pts, grid_shape_1=np.array(SHAPE), t=np.arange(S) * 2.0, tracks=ts)


def make(cls, root, inputs, **params):
    n = cls("n", tk.Canvas(root))
    n.build_body()
    n.set_params(dict({"width": "300"}, **params))
    n.compute(inputs)
    return n


CASES = [(TrackingErrorNode, ("tracks", "cam_params")), (TriangulationErrorNode, None), (SurfaceFieldsNode, None)]


@pytest.mark.parametrize("cls,keys", CASES)
def test_every_quantity_view_statistic_and_video(cls, keys, root, data, tmp_path):
    inp = {k: v for k, v in data.items() if keys is None or k in keys}
    n = make(cls, root, inp, files=str(tmp_path / "f.npz"))
    if cls is SurfaceFieldsNode:
        n._last_inputs = inp
        n.run_fields(headless=True)
        assert n._f, n._face_var.get()
        assert np.nanmedian(n._f[0]["disp"][5] - n._f[0]["disp"][1], axis=(0, 1)) == pytest.approx([8, 0, 0], abs=.05)
    for q in cls.QUANTITIES:
        for view in cls.VIEWS:
            n.set_params(dict(quantity=q, view=view, camera="3", style="cells + arrows"))
            im = n.render(n.cfg(), 2)
            assert im.ndim == 3 and im.dtype == np.uint8 and im.std() > 1
    n.set_params(dict(quantity=cls.FIRST, view="flat", rows="2:6"))
    st = n.run_analysis(headless=True)
    assert st["cams"][2]["total"] is not None                              # camera 3 is used although absent at first
    n.set_params(dict(stat="RMS over time"))
    n.render(n.cfg(), 0)
    n.save_table(str(tmp_path / "t.csv"))
    n.set_params(dict(stat="this time", video_file=str(tmp_path / "v.mp4"), fps="4"))
    v = cv2.VideoCapture(n.run_video(headless=True))
    assert (v.get(cv2.CAP_PROP_FRAME_COUNT), v.get(cv2.CAP_PROP_FPS)) == (5, 4)
    v.release()
    assert not list(tmp_path.glob("*.part*"))
    for ext in ("pdf", "svg", "tif", "png"):
        n.set_params(dict(fig_dpi="100"))
        n.save_figure(str(tmp_path / f"x.{ext}"))
        assert (tmp_path / f"x.{ext}").stat().st_size > 1000
    from PIL import Image
    with Image.open(tmp_path / "x.tif") as im:
        assert np.asarray(im).std() > 1
        assert im.info["dpi"][0] == 100 and im.width == pytest.approx(n.cfg()["fig_width"] / 25.4 * 100, rel=.02)


def test_triangulation_error_size(root, data):
    n = make(TriangulationErrorNode, root, data, remove_initial="0", rows="2:6")
    tot = n.run_analysis(headless=True)["cams"]
    for c in range(4):                                   # noise 0.1 px per axis; the fit takes 3 of 8 degrees of freedom
        assert tot[c]["total"][1] == pytest.approx(0.1 * np.sqrt(2 * 5 / 8), rel=0.35)
    assert n._d["p0"].shape == (4, len(mesh()), 2) and np.isfinite(n.initial()["err"][2]).all()


def test_mapping_of_unaligned_lists_and_thinning(root, data, tmp_path):
    X, P = mesh(), data["tracks"]["p0"]
    order = np.random.default_rng(0).permutation(len(X))
    n = make(PointMappingViewNode, root, dict(obj_pts=[X, X[order]], img_pts=[P[0], P[1][order]]))
    C = n.compute(n._last_inputs)["common"]
    assert np.allclose(C[0], P[0]) and np.allclose(C[1], P[1])
    n = make(PointMappingViewNode, root, dict(tracks=data["tracks"]))
    assert np.allclose(n._t["P"], P) and n._t["names"] == list("abcd") and n._photo_files(4)[0].endswith("p.jpg")
    x, y = np.meshgrid(np.arange(40) * 50.0, np.arange(30) * 50.0)          # 1200 mappings, one of them wrong
    a = np.c_[x.ravel(), y.ravel()] + 100
    b = a * [.8, 1] + [300, 40]
    b[615] = [2300, 100]
    n = make(PointMappingViewNode, root, dict(img_pts=np.stack([a, b])), width="600", group="1")
    n.render(n.cfg())
    assert len(n._pairs[0].groups) == 1200
    n.set_params(dict(group="20"))
    n.render(n.cfg())
    n.set_params(dict(fig_width="90", fig_dpi="200"))
    from PIL import Image
    for ext in ("tif", "pdf", "png"):
        n.save_figure(str(tmp_path / f"m.{ext}"))
        assert (tmp_path / f"m.{ext}").stat().st_size > 1000
    with Image.open(tmp_path / "m.tif") as im:
        assert im.width == pytest.approx(90 / 25.4 * 200, abs=2)
    n.render(n.cfg())
    G = n._pairs[0].groups
    assert len(G) < 1200 / 8 and sum(len(g) for _i, g in G) == 1200
    assert (615, 1) in [(i, len(g)) for i, g in G]                         # the wrong one is still drawn by itself


@pytest.mark.parametrize("cls", [c for c, _k in CASES] + [PointMappingViewNode])
def test_inspector_opens_and_every_setting_has_a_tooltip(cls, root, data):
    inp = dict(img_pts=data["tracks"]["p0"]) if cls is PointMappingViewNode else data
    n = make(cls, root, inp)
    if "row" in n._vars:
        n.set_params(dict(row="4"))
    n.open_inspector()
    for size in ("900x500", "1200x800"):
        n._inspector_win.geometry(size)
        n._inspector_win.update()
        n.draw()
        v = n._view
        h, w = v.img.shape[:2]                             # the whole picture fills the view
        assert v.scale == pytest.approx(min(v.canvas.winfo_width() / w, v.canvas.winfo_height() / h), rel=.02)
    assert n.get_params().get("row", "4") == "4"
    assert not any("Failed to build" in str(w.cget("text")) for w in n._inspector_body.winfo_children()
                   if isinstance(w, tk.Label))
    assert set(n._vars) <= set(n.MY_TIPS)
    p = n.get_params()
    m = cls("m", tk.Canvas(root))
    m.build_body()
    m.set_params(p)
    assert m.get_params() == p
    n.close_inspector()


def test_filters_in_surface_fields(root, data, tmp_path):
    n = make(SurfaceFieldsNode, root, data, files=str(tmp_path / "f.npz"), view="flat", quantity="gmax")
    n._last_inputs = data
    n.run_fields(headless=True)
    raw = n.values(n.cfg(), 2)[0]
    seen = [raw]
    for kind in ("median", "bilateral"):
        for on in ("strain", "displacement"):
            for tf in ("none", "median"):
                n.set_params(dict(filter=kind, filter_on=on, time_filter=tf))
                v = n.values(n.cfg(), 2)[0]
                assert np.array_equal(np.isfinite(v), np.isfinite(raw))
                assert all(not np.allclose(v, s, equal_nan=True) for s in seen)
                assert np.nanmedian(v) < np.nanmedian(raw)                 # the true strain is 0
                seen.append(v)
    assert n.compute(data)["strain_1"].shape == (S, *SHAPE, 3)
    assert "filter: bilateral 3x3 + median of 5 times" in n.titles(n.cfg(), 2)[1]
    assert n.compare(n.cfg(), 2).std() > 1
    key = n.data_key(n.cfg())
    n.set_params(dict(filter="adaptive", filter_outlier="0", time_filter="adaptive"))
    a = n.values(n.cfg(), 2)[0]
    n.set_params(dict(filter_quiet="3"))
    b = n.values(n.cfg(), 2)[0]
    assert not np.allclose(a, b, equal_nan=True) and np.nanmedian(b) < np.nanmedian(raw)
    n.set_params(dict(filter_half="2"))
    assert n.data_key(n.cfg()) != key                                      # statistics are then out of date
    p = n.save_filtered(str(tmp_path / "out"), headless=True)
    v = n.values(n.cfg(), 2)[0]
    m = make(SurfaceFieldsNode, root, {}, files=p[0], view="flat", quantity="gmax")
    assert np.allclose(m.values(m.cfg(), 2)[0], v, atol=1e-5, equal_nan=True)
    with pytest.raises(ValueError, match="choose a filter"):
        m.save_filtered(str(tmp_path / "out"), headless=True)


def test_hold_medians_in_surface_fields(root, tmp_path):
    cam, X = cameras(), mesh()
    cams, rng = sf.cams_of(cam), np.random.default_rng(1)
    lev = np.r_[0, 0, 3, np.full(12, 6.0), 9, np.full(12, 12.0)]
    pts = np.stack([sf.project_all(cams, X + [v, 0, 0]) for v in lev]) + rng.normal(0, .1, (len(lev), 4, len(X), 2))
    inp = dict(cam_params=cam, img_pts_1=pts, grid_shape_1=np.array(SHAPE), t=np.arange(len(lev)) * 2.0,
               img_pts_0_1=sf.project_all(cams, X))
    n = make(SurfaceFieldsNode, root, inp, files=str(tmp_path / "f.npz"), view="flat", quantity="gmax")
    n.run_fields(headless=True)
    before = (tmp_path / "f.npz").read_bytes()
    p = n.save_holds(str(tmp_path / "out"), headless=True)
    assert "2 holds, 12 photos each" in n._info_var.get()
    m = make(SurfaceFieldsNode, root, {}, files=p[0], view="flat", quantity="gmax")
    assert m.n_rows(0) == 2 and m._f[0]["n_photos"].tolist() == [12, 12]
    assert np.nanmedian(m._f[0]["disp"][..., 0], (1, 2)) == pytest.approx([6, 12], abs=.05)
    assert np.nanmedian(m.values(m.cfg(), 0)[0]) < .5 * np.nanmedian(n.values(n.cfg(), 8)[0])      # true strain 0
    assert (tmp_path / "f.npz").read_bytes() == before
    for name in ("g.npz", "g__holds.npz"):                                 # the second would be replaced by the first's
        (tmp_path / name).write_bytes(before)
    two = make(SurfaceFieldsNode, root, {}, files=f"{tmp_path / 'g.npz'}\n{tmp_path / 'g__holds.npz'}")
    with pytest.raises(ValueError, match="another folder"):
        two.save_holds(str(tmp_path), headless=True)
    n = make(SurfaceFieldsNode, root, inp, files=str(tmp_path / "f.npz"), hold_min="20")
    with pytest.raises(ValueError, match="no hold"):
        n.save_holds(str(tmp_path / "out"), headless=True)
