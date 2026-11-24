"""Synthetic multi-camera recordings of a cyclic structural test, for the
Multi-Camera Sync engine tests.

A loading protocol (blocks of cycles separated by holds) defines the true
specimen displacement x(t). Every camera samples it at its own true frame
times (offset start, interval error, jitter, missed frames, a stall), sees
it with its own scale / sign / direction, adds tracking noise and a few
spikes. The engine only gets the frames and the NOMINAL interval; the true
frame times are returned for checking.
"""

from __future__ import annotations

import numpy as np

from node_editor.multicam_sync_engine import CameraSeries


def protocol(t: np.ndarray, blocks=((20, 2, 0.05, 1.0), (90, 2, 0.04, 2.0), (170, 2.25, 0.03, 3.0),
                                    (290, 2, 0.025, 4.0))) -> np.ndarray:
    """Displacement (arbitrary units) at times t. blocks: (start s, cycles,
    frequency Hz, amplitude). The specimen holds still in between; blocks of
    whole cycles end back at their start level, the third one (2.25 cycles)
    holds at its last peak."""
    x = np.zeros_like(t, dtype=np.float64)
    level = 0.0
    for start, cycles, f, amp in blocks:
        dur = cycles / f
        m = (t >= start) & (t < start + dur)
        ph = 2 * np.pi * f * (t[m] - start)
        x[m] = level + amp * np.sin(ph)
        level = level + amp * np.sin(2 * np.pi * cycles)
        x[t >= start + dur] = level
    return x


def make_camera(name, t_true_start, dt_nom, rate_err=0.0, jitter=0.0, n_frames=None, duration=420.0,
                drop_every=0, stall_at=None, stall_s=0.0, scale=(10.0, 3.0), noise=0.05, n_spikes=0,
                seed=0, P=4):
    """Returns (CameraSeries, true times of every frame)."""
    rng = np.random.default_rng(seed)
    dt_true = dt_nom * (1.0 + rate_err)
    n = n_frames or int(duration / dt_nom)
    steps = np.full(n, dt_true) + rng.uniform(-jitter, jitter, n) * dt_nom
    if drop_every:
        steps[drop_every::drop_every] += dt_true               # a missed frame every N
    if stall_at is not None:
        steps[stall_at] += stall_s
    t = t_true_start + np.concatenate([[0.0], np.cumsum(steps[:-1])])
    x = protocol(t)
    su, sv = scale
    pts = np.zeros((n, P, 2))
    for p in range(P):
        pts[:, p, 0] = 100 + 50 * p + su * x + rng.normal(0, noise, n)
        pts[:, p, 1] = 200 + 30 * p + sv * x + rng.normal(0, noise, n)
    for _ in range(n_spikes):
        k = rng.integers(0, n)
        pts[k, :, :] += rng.uniform(60, 150)
    cam = CameraSeries(name=name, n_frames=n, dt_nom=dt_nom, frames=np.arange(n), points=pts,
                       image_size=(1920, 1080))
    return cam, t
