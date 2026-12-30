# node_editor/track_split.py
"""
Faster tracking of long photo sequences: every camera's photos are cut into
pieces that are tracked at the same time in separate processes.

Why it gives the same answer: with a fixed reference (key_cc = 0) every
template comes from the reference photo, so a photo's result does not depend
on the photos before it, except for where the search starts. The first
photo of a piece is searched like the first photo of a run ('first_search'
around the reference position), so 'first_search' must cover the largest
motion of the whole test, not only that of the first photo.

Check: a piece starts with the last photo of the piece before it, so that
photo is tracked twice. track_split reports, per joint, how many points
differ by more than JOINT_TOL px or were found by only one side.

Finished pieces are written to '<result file>.parts' and used again when a
cancelled run is started again with the same points, photos and settings.
Processes run with lower priority, so the computer stays usable. No Tk.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict

import numpy as np

from node_editor import mesh_tracking_engine as mt

JOINT_TOL = 0.1            # px


def _start_worker() -> None:
    import cv2
    cv2.setNumThreads(1)
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)          # below normal
        else:
            os.nice(5)
    except Exception:                                               # noqa: BLE001
        pass


def _track_piece(job: dict, frames: list, s: mt.TrackSettings, neighbors, path: str) -> str:
    r = mt.track_camera(job["files"], frames, job["p0"], job["ref_file"], s, neighbors)
    tmp = path + ".tmp.npz"
    np.savez(tmp, pts=r["pts"], cc=r["cc"], status=r["status"])
    os.replace(tmp, path)
    return path


def cut(n: int, size: int) -> list[tuple[int, int]]:
    """0..n in pieces of about `size` photos: [(start, end), ...]."""
    k = max(1, int(round(n / max(1, size))))
    e = np.linspace(0, n, k + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(e[:-1], e[1:]) if b > a]


def _signature(job, frames, s) -> str:
    h = hashlib.sha1(np.nan_to_num(np.asarray(job["p0"], float), nan=-1).round(4).tobytes())
    names = [os.path.basename(job["files"][i]) for i in frames]
    h.update(json.dumps([names, os.path.basename(job["ref_file"]), asdict(s)], sort_keys=True).encode())
    return h.hexdigest()[:12]


def track_split(jobs: list, s: mt.TrackSettings, neighbors, processes: int, parts_dir: str, piece: int = 60,
                progress=None, cancel=None) -> tuple[list, list[str]]:
    """jobs as for mt.track_all. progress(camera, photos done, photos). -> (results like
    mt.track_all, joint check lines). After cancel: InterruptedError (finished pieces are kept)."""
    if s.key_cc > 0:
        raise ValueError("several processes need a fixed reference: set 'key ZNCC' to 0")
    os.makedirs(parts_dir, exist_ok=True)
    plan = []                                                  # (camera, start, end, frames incl. overlap, file)
    for c, j in enumerate(jobs):
        if j is None:
            continue
        for a, b in cut(len(j["frames"]), piece):
            fr = [int(f) for f in j["frames"][max(0, a - 1):b]]
            plan.append((c, a, b, fr, os.path.join(parts_dir, f"cam{c + 1}_{a:05d}_{_signature(j, fr, s)}.npz")))
    done = [0] * len(jobs)

    def tell(c, a, b):
        done[c] += b - a
        if progress is not None:
            progress(c, done[c], len(jobs[c]["frames"]))
    todo = []
    for p in plan:
        if os.path.isfile(p[4]):
            tell(*p[:3])
        else:
            todo.append(p)
    todo.sort(key=lambda p: p[1])                                 # all cameras advance together
    if todo:
        ex = ProcessPoolExecutor(max(1, int(processes)), initializer=_start_worker)
        try:
            fut = {}
            for p in todo:
                j = jobs[p[0]]
                fut[ex.submit(_track_piece, {k: j[k] for k in ("files", "p0", "ref_file")}, p[3], s, neighbors, p[4])] = p
            left = set(fut)
            while left:
                ok, left = wait(left, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in ok:
                    f.result()
                    tell(*fut[f][:3])
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("cancelled")
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
    out, notes = [None] * len(jobs), []
    for c, j in enumerate(jobs):
        if j is None:
            continue
        S, N = len(j["frames"]), len(j["p0"])
        r = {"pts": np.full((S, N, 2), np.nan), "cc": np.zeros((S, N)), "status": np.zeros((S, N), np.int8), "done": S}
        worst, lost, joints = 0, 0, 0
        for _c, a, b, fr, path in (p for p in plan if p[0] == c):
            with np.load(path) as z:
                q = {k: z[k] for k in ("pts", "cc", "status")}
            if a > 0:
                d = np.linalg.norm(q["pts"][0] - r["pts"][a - 1], axis=1)
                worst += int((d > JOINT_TOL).sum())
                lost += int((np.isfinite(q["pts"][0, :, 0]) != np.isfinite(r["pts"][a - 1, :, 0])).sum())
                joints += 1
            for k in q:
                r[k][a:b] = q[k][1 if a > 0 else 0:]
        out[c] = r
        if joints:
            notes.append(f"camera {c + 1}: {joints} joints, {joints * int(np.isfinite(j['p0'][:, 0]).sum())} points tracked "
                         f"twice, {worst} differ by more than {JOINT_TOL} px, {lost} found by one side only")
    return out, notes


def clear_parts(parts_dir: str) -> None:
    """Remove the piece files (called after the whole result is saved)."""
    if parts_dir.endswith(".parts") and os.path.isdir(parts_dir):
        for _ in range(3):
            shutil.rmtree(parts_dir, ignore_errors=True)
            if not os.path.isdir(parts_dir):
                return
            time.sleep(0.5)
