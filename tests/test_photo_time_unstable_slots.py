"""Slots in an unstable run: jittered steps (3 s then 1 s for a 2 s timer)
are not missed shots; a gap that stays is (DJI1Pro_Right, 0924)."""

import numpy as np

from node_editor.photo_time_engine import _unstable_slots


def test_jitter_is_not_a_missed_shot():
    te = np.array([0, 2, 5, 6, 8, 10, 13, 14, 16], float)
    assert _unstable_slots(te, 1.9915).tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8]


def test_real_missed_shot_counts():
    te = np.array([0, 2, 4, 8, 10, 12], float)          # one shot missed between 4 and 8
    assert _unstable_slots(te, 2.0).tolist() == [0, 1, 2, 4, 5, 6]


def test_dji_long_step_then_short():
    te = np.array([0, 2, 7, 8, 10], float)              # 0924 DJI1 photo 3134: 5 s then 1 s = one missed shot
    assert _unstable_slots(te, 1.9915).tolist() == [0, 1, 3, 4, 5]
