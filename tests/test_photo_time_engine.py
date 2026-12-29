"""Photo timestamp refinement: EXIF reader, core algorithm on synthetic data.

Run with `pytest -s tests/test_photo_time_engine.py` to see the accuracy report.
"""

import time

import numpy as np
import pytest
from PIL import Image

from node_editor import exif_time
from node_editor.photo_time_engine import (
    GAP_BEFORE, HAS_SUBSEC, MANUAL_BREAK, MANUAL_LOCK, OUTLIER_AUTO, OUTLIER_MANUAL, REF_POINT,
    STABLE, SUBSEC_INVALID, ExifTimes, ManualEdits, RefineParams, export_csv, export_npz,
    export_xlsx, format_abs_time, parse_abs_time, parse_datetime, parse_file_number, parse_tz,
    refine,
)
from synth_photo_times import STANDARD_PLAN, make_sequence


def plan(T=2.002, jitter=0.0003):
    return [("stable", 1200, T, jitter, 0.01), ("unstable", 300, 1.2, 2.9), ("stable", 1500, T, jitter, 0.005),
            ("pause", 137.3), ("unstable", 200, 1.2, 2.9), ("stable", 800, T, jitter, 0.01)]


def coverage_mask(s, r):
    tt = s.tau_true(r.origin_epoch)
    return (tt >= r.tau_lo - 1e-9) & (tt <= r.tau_hi + 1e-9)


def undecidable(s):
    """Photos next to a corrupted record that was shifted into a free slot
    next to a missed shot: the records are then self-consistent, so no
    method can tell. Excluded from the strict 100% coverage check."""
    out = np.zeros(len(s.cam), bool)
    for o in s.outliers:
        if np.any(np.abs(s.missed_before - o) <= 1):
            out[max(0, o - 2):o + 3] = True
    return out


# ══ helpers ══════════════════════════════════════════════════════════

def test_time_string_helpers():
    assert parse_tz("+08:00") == 480 and parse_tz("-0530") == -330 and parse_tz("Z") == 0
    assert parse_tz("bogus") is None
    sec, frac, tz = parse_datetime("2016:03:01 08:00:05")
    assert frac == "" and tz is None
    assert parse_datetime("2024-05-01 09:30:00.123456+08:00")[1:] == ("123456", 480)
    assert parse_datetime("not a date") is None
    ai, af = parse_abs_time("2024-05-01 09:30:00.250000+08:00")
    assert format_abs_time(ai, af, 480) == "2024-05-01 09:30:00.250000+08:00"
    assert format_abs_time(ai, af + 0.9999996, 0) == "2024-05-01 01:30:01.250000+00:00"
    assert parse_file_number("G0010453.JPG") == ("G001", 453)
    assert parse_file_number("IMG_0012.jpg") == ("IMG_", 12)
    assert parse_file_number("photo.jpg") == ("", -1)


def test_exif_reader_reads_header_only(tmp_path):
    path = tmp_path / "G0010001.JPG"
    exif = Image.Exif()
    exif[0x0132] = "2020:01:01 00:00:00"
    ifd = exif.get_ifd(0x8769)
    ifd[0x9003] = "2016:03:01 08:00:05"
    ifd[0x9291] = "7950"
    ifd[0x9011] = "+08:00"
    Image.new("RGB", (16, 16), "gray").save(path, exif=exif.tobytes())
    plain = tmp_path / "plain.jpg"
    Image.new("RGB", (16, 16)).save(plain)

    info = exif_time.read_exif_time(str(path))
    assert info == {"datetime": "2016:03:01 08:00:05", "subsec": "7950", "offset": "+08:00"}
    assert exif_time.read_exif_time(str(plain)) is None
    assert exif_time.read_exif_time(str(tmp_path / "missing.jpg")) is None

    cache = {}
    out = exif_time.read_exif_times([str(path), str(plain)], cache=cache)
    assert out[0]["subsec"] == "7950" and out[1] is None
    assert str(path) in cache
    # a cached entry with a matching signature is reused without reading
    cache[str(path)]["subsec"] = "1234"
    assert exif_time.read_exif_times([str(path)], cache=cache)[0]["subsec"] == "1234"
    ex = ExifTimes.from_records([str(path), str(plain)], out)
    assert ex.ok.tolist() == [True, False] and ex.tz_min[0] == 480 and ex.file_num[0] == 1


def test_exif_subsec_leading_spaces_are_zeros(tmp_path):
    """GoPro writes SubSecTimeOriginal right-aligned in 4 characters: ' 820' = 0.0820 s."""
    for raw, want in ((" 820", "0820"), ("  50", "0050"), ("7950", "7950"), ("5", "5"), ("82  ", "82")):
        path = tmp_path / f"G{len(raw)}_{want}.JPG"
        exif = Image.Exif()
        ifd = exif.get_ifd(0x8769)
        ifd[0x9003] = "2016:03:01 08:00:05"
        ifd[0x9291] = raw
        Image.new("RGB", (16, 16), "gray").save(path, exif=exif.tobytes())
        assert exif_time.read_exif_time(str(path))["subsec"] == want, raw
    assert exif_time._subsec(b" 820\x00") == "0820"
    assert exif_time._subsec(b"   \x00") == ""
    assert exif_time._ascii(b" 2016:03:01 \x00") == "2016:03:01"          # other tags still stripped



# ══ accuracy / coverage on synthetic data ═══════════════════════════

CONFIGS = {
    "whole seconds": dict(digits=0),
    "2 sub-second digits": dict(digits=2),
    "4 sub-second digits": dict(digits=4),
    "mixed 0/2/4 digits": dict(digit_mix=[(0, 0.3), (2, 0.3), (4, 0.4)]),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_synthetic_accuracy_and_coverage(name):
    rows = []
    for seed in range(3):
        s = make_sequence(STANDARD_PLAN, seed=seed, n_outliers=8, n_deleted=5, **CONFIGS[name])
        r = refine(s.ex, RefineParams())
        tt = s.tau_true(r.origin_epoch)
        inside = coverage_mask(s, r)
        assert inside[~undecidable(s)].all(), f"{name} seed {seed}: {np.flatnonzero(~inside)}"
        assert inside.mean() >= 0.999

        err = r.tau_est - tt
        clean = ~np.isin(np.arange(len(tt)), s.outliers)
        stable = (r.flags & STABLE) > 0
        rec_err = r.rec + 0.5 * r.res - tt          # the record, taken at the middle of its interval
        rec_floor_err = r.rec - tt                  # the record as is
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        rows.append((seed, float(np.max(np.abs(err[clean]))), rms(err[clean]),
                     rms(err[stable & clean]), rms(rec_err[clean]), rms(rec_floor_err[clean]),
                     inside.mean()))
        # better than using the records directly
        assert rms(err[clean]) <= rms(rec_err[clean]) + 1e-6
        assert rms(err[stable & clean]) < 0.25 * rms(rec_err[stable & clean]) + 1e-4

    print(f"\n{name}: seed | max|err| | rms | rms(stable) | rms(record mid) | rms(record) | inside")
    for row in rows:
        print("  {} | {:.5f} | {:.5f} | {:.5f} | {:.5f} | {:.5f} | {:.2%}".format(*row))


def test_whole_seconds_stable_segments_resolve_far_below_one_second():
    s = make_sequence(plan(), seed=1, digits=0, n_outliers=8, n_deleted=5)
    r = refine(s.ex, RefineParams())
    tt = s.tau_true(r.origin_epoch)
    stable = ((r.flags & STABLE) > 0) & ~np.isin(np.arange(len(tt)), s.outliers)
    err = np.abs(r.tau_est - tt)[stable]
    assert np.sqrt(np.mean(err ** 2)) < 0.01 and err.max() < 0.05
    long = [g for g in r.segments if g.kind == "stable" and g.count > 700]
    assert len(long) == 3
    for g in long:
        assert g.T_lo <= 2.002 <= g.T_hi and g.T_hi - g.T_lo < 1e-4
        print(f"\nT = {g.T:.7f} s, range [{g.T_lo:.7f}, {g.T_hi:.7f}], {g.count} photos")


def test_missed_shots_are_slots_not_longer_intervals():
    s = make_sequence(plan(), seed=4, digits=4, n_outliers=0, n_deleted=0)
    r = refine(s.ex, RefineParams())
    stable_truth = s.kind == 1
    missed = np.zeros(len(s.cam), bool)
    missed[s.missed_before] = True
    flagged = (r.flags & GAP_BEFORE) > 0
    stable = (r.flags & STABLE) > 0
    hits = missed & stable_truth & stable
    assert flagged[hits].mean() >= 0.95
    assert (flagged & stable & ~missed).sum() <= 2
    for g in r.segments:
        if g.kind == "stable" and g.count > 300:
            assert abs(g.T - 2.002) < 2e-5           # T is not stretched by the gaps


@pytest.mark.parametrize("quant", ["floor", "round"])
def test_quantization_mode_detected_from_mixed_resolution(quant):
    s = make_sequence(plan(), seed=2, digit_mix=[(0, 0.5), (4, 0.5)], quant=quant, n_outliers=4)
    r = refine(s.ex, RefineParams(quant_mode="auto"))
    assert r.quant_mode_used == quant
    assert coverage_mask(s, r)[~undecidable(s)].all()


def test_constant_subseconds_are_ignored():
    s = make_sequence(plan(), seed=0, digits=0)
    records = [{"datetime": f"2016:03:01 08:00:{i % 60:02d}", "subsec": "00", "offset": "+08:00"}
               for i in range(50)]
    ex = ExifTimes.from_records([f"IMG_{i:04d}.JPG" for i in range(50)], records)
    r = refine(ex, RefineParams())
    assert (r.flags & SUBSEC_INVALID).all() and not (r.flags & HAS_SUBSEC).any()
    assert np.all(r.res == 1.0)
    assert len(s.ex) > 0


def test_clock_correction_offset_and_drift():
    s = make_sequence(STANDARD_PLAN, seed=3, digits=4, drift=50e-6, offset=3.7)
    refs = [{"file": s.ex.names[k], "time": format_abs_time(s.true_base_utc, float(s.true[k]), 0),
             "sigma": 0.001} for k in (10, 2000, 3900)]
    true_rel = s.true - s.true[0]

    r = refine(s.ex, RefineParams(), ManualEdits(ref_points=refs, zero_file=s.ex.names[0]))
    assert abs(r.clock["c1"] - 1 / (1 + 50e-6)) < 1e-6
    assert np.max(np.abs(r.t_est - true_rel)) < 0.002
    assert all(abs(x) < 0.001 for x in r.clock["residuals"])
    assert (r.flags[[10, 2000, 3900]] & REF_POINT).all()
    true_zero = format_abs_time(s.true_base_utc, float(s.true[0]), 480)
    assert r.t_zero_abs[:22] == true_zero[:22]

    one = refine(s.ex, RefineParams(), ManualEdits(ref_points=refs[:1], zero_file=s.ex.names[0]))
    assert one.clock["c1"] == 1.0                       # one point: offset only
    assert abs(one.t_zero_abs[:19] == true_zero[:19])


def test_time_base_from_another_camera():
    s = make_sequence(STANDARD_PLAN, seed=3, digits=4)
    r0 = refine(s.ex, RefineParams())
    base = format_abs_time(r0.origin_epoch, r0.zero_rel - 100.0, 0)    # 100 s before photo 0
    r = refine(s.ex, RefineParams(), time_base=base)
    assert abs(r.t_est[0] - 100.0) < 1e-5
    np.testing.assert_allclose(r.t_est - r.t_est[0], r0.t_est - r0.t_est[0], atol=1e-6)


def test_manual_edits():
    s = make_sequence(plan(), seed=5, digits=4, n_outliers=0)
    names = s.ex.names
    base = refine(s.ex, RefineParams())
    lock_time = format_abs_time(base.origin_epoch, base.zero_rel + float(base.t_est[100]) + 0.25, 0)
    edits = ManualEdits(outliers=[names[50]], locks={names[100]: [lock_time, 0.001]},
                        breaks_before=[names[600]], zero_file=names[10])
    r = refine(s.ex, RefineParams(), edits)
    assert r.flags[50] & OUTLIER_MANUAL and r.flags[100] & MANUAL_LOCK and r.flags[600] & MANUAL_BREAK
    assert abs(r.t_est[100] - (base.t_est[100] - base.t_est[10] + 0.25)) < 1e-6
    assert r.t_est[10] == 0.0
    assert r.seg_id[599] != r.seg_id[600]
    # a manual outlier still gets a time from its neighbours
    assert r.t_lo[50] <= r.t_est[50] <= r.t_hi[50] and np.isfinite(r.t_sigma[50])
    # the edits survive a round trip through the project-file dict
    assert ManualEdits.from_dict(edits.to_dict()).to_dict() == edits.to_dict()
    assert RefineParams.from_dict(RefineParams(nominal_dt=2.0).to_dict()).nominal_dt == 2.0

    forced = refine(s.ex, RefineParams(), ManualEdits(force_kind=[[names[200], names[400], "unstable"]]))
    assert not (forced.flags[200:401] & STABLE).any()


def test_outputs_and_exports(tmp_path):
    s = make_sequence(STANDARD_PLAN, seed=0, digits=2, n_outliers=8, n_deleted=5)
    r = refine(s.ex, RefineParams())
    N = len(s.ex)
    for arr in (r.t_est, r.t_lo, r.t_hi, r.t_sigma, r.seg_id, r.slot, r.flags):
        assert arr.shape == (N,)
    assert r.dt_est.shape == (N - 1,) and r.t_est.dtype == np.float64
    assert np.all(r.t_lo <= r.t_est + 1e-12) and np.all(r.t_est <= r.t_hi + 1e-12)
    assert np.all(np.diff(r.slot) >= 1)
    assert r.t_est[0] == 0.0 and r.t0_abs == r.t_zero_abs

    export_npz(r, str(tmp_path / "t.npz"))
    data = np.load(tmp_path / "t.npz")
    np.testing.assert_array_equal(data["t_est"], r.t_est)
    assert str(data["t_zero_abs"]) == r.t_zero_abs
    export_csv(r, str(tmp_path / "t.csv"))
    lines = (tmp_path / "t.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == N + 1 and lines[1].split(",")[2].startswith("2016-03-01 ")
    export_xlsx(r, str(tmp_path / "t.xlsx"))
    from openpyxl import load_workbook
    wb = load_workbook(tmp_path / "t.xlsx")
    assert wb["photos"].max_row == N + 1 and wb["segments"].max_row == len(r.segments) + 1


def test_photos_without_exif_get_times_from_neighbours():
    s = make_sequence(plan(), seed=6, digits=4)
    records = [None if i in (30, 31, 2000) else
               {"datetime": f"{y}", "subsec": "", "offset": ""} for i, y in enumerate(range(len(s.ex)))]
    ok_records = []
    for i in range(len(s.ex)):
        if i in (30, 31, 2000):
            ok_records.append(None)
        else:
            sec = int(s.ex.sec_local[i])
            t = time.gmtime(sec)
            ok_records.append({"datetime": time.strftime("%Y:%m:%d %H:%M:%S", t),
                               "subsec": s.ex.subsec[i], "offset": "+08:00"})
    assert len(records) == len(ok_records)
    ex = ExifTimes.from_records(s.ex.paths, ok_records)
    r = refine(ex, RefineParams())
    assert coverage_mask(s, r).all()
    assert np.all(r.t_sigma[[30, 31, 2000]] < 1.5)


def test_performance_5000_photos():
    big = [("stable", 2000, 2.002, 0.0003, 0.01), ("unstable", 500, 1.2, 2.9),
           ("stable", 2000, 2.002, 0.0003, 0.01), ("unstable", 500, 1.2, 2.9)]
    for digits in (0, 4):
        s = make_sequence(big, seed=9, digits=digits, n_outliers=10, n_deleted=5)
        t0 = time.perf_counter()
        r = refine(s.ex, RefineParams())
        elapsed = time.perf_counter() - t0
        print(f"\n{len(s.ex)} photos, {digits} sub-second digits: {elapsed:.2f} s")
        assert elapsed < 5.0
        assert coverage_mask(s, r)[~undecidable(s)].all()
