# node_editor/job_progress.py
"""
Background jobs with a progress dialog (Tk), for long computations started
from an inspector (detections in Camera Calibration 2 ...).

    job = run_job(node, "Detect all", work, on_done)

work(job) runs in a worker thread and reports with
    job.step(done, total, text, metric)   -- total 0 = unknown (moving bar)
    job.check()                           -- raises InterruptedError after Cancel
on_done(result) runs in the Tk thread (not after Cancel or an error; an
error is shown in a message box). When the job takes longer than
SHOW_AFTER_S, a dialog shows: what it is doing now (text), a progress bar,
elapsed time, estimated remaining time (from the steps done so far), and a
performance index (metric, e.g. '12.4 Mpx/s, 3 images/s'; without one, the
rate of steps). The dialog is modal (the settings must not change while
the job runs) and has Cancel.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

SHOW_AFTER_S = 0.5
POLL_MS = 100


def fmt_s(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Job:
    def __init__(self, title: str):
        self.title = title
        self.cancel = threading.Event()
        self.done, self.total, self.text, self.metric = 0, 0, "starting ...", ""
        self.finished, self.result, self.error = False, None, None
        self.t0 = time.perf_counter()

    def step(self, done: int, total: int | None = None, text: str | None = None, metric: str | None = None) -> None:
        self.done = int(done)
        if total is not None:
            self.total = int(total)
        if text is not None:
            self.text = text
        if metric is not None:
            self.metric = metric
        self.check()

    def check(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("cancelled")

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def eta(self) -> float | None:
        if self.total > 0 and self.done > 0:
            return self.elapsed * (self.total - self.done) / self.done
        return None


def run_job(node, title: str, work, on_done, error_title: str | None = None, on_finally=None) -> Job:
    """Start work(job) in a thread; poll it from node.canvas; on_done(result)
    in the Tk thread; on_finally() always last (also after Cancel / an error).
    node._dlg_parent() is the dialogs' parent."""
    job = Job(title)

    def body():
        try:
            job.result = work(job)
        except InterruptedError:
            job.error = "cancelled"
        except Exception as e:                                  # reported in the UI
            job.error = f"{type(e).__name__}: {e}"
        finally:
            job.finished = True
    threading.Thread(target=body, daemon=True, name=f"job-{title}").start()
    dlg = {"win": None}

    def poll():
        if not job.finished:
            if job.elapsed > SHOW_AFTER_S:
                _show(node, job, dlg)
            try:
                node.canvas.after(POLL_MS, poll)
            except tk.TclError:
                pass
            return
        _close(dlg)
        try:
            if job.error == "cancelled":
                return
            if job.error:
                messagebox.showerror(error_title or title, job.error, parent=node._dlg_parent())
                return
            try:
                on_done(job.result)
            except tk.TclError:
                pass
        finally:
            if on_finally is not None:
                on_finally()
    try:
        node.canvas.after(20, poll)
    except tk.TclError:
        pass
    return job


def _show(node, job: Job, dlg: dict) -> None:
    try:
        if dlg["win"] is None or not dlg["win"].winfo_exists():
            parent = node._dlg_parent()
            win = tk.Toplevel(parent)
            win.title(job.title)
            win.transient(parent)
            win.resizable(False, False)
            f = tk.Frame(win, padx=14, pady=10)
            f.pack(fill="both", expand=True)
            tk.Label(f, text=job.title, font=("Arial", 10, "bold"), anchor="w").pack(fill="x")
            text = tk.Label(f, text="", font=("Arial", 9), anchor="w", justify="left", wraplength=420)
            text.pack(fill="x", pady=(4, 2))
            bar = ttk.Progressbar(f, mode="determinate", length=420)
            bar.pack(fill="x", pady=4)
            times = tk.Label(f, text="", font=("Consolas", 9), anchor="w")
            times.pack(fill="x")
            metric = tk.Label(f, text="", font=("Consolas", 9), fg="#1f4e8c", anchor="w", justify="left")
            metric.pack(fill="x")
            btn = tk.Button(f, text="Cancel", width=10, command=job.cancel.set)
            btn.pack(pady=(8, 0))
            win.protocol("WM_DELETE_WINDOW", job.cancel.set)
            win.bind("<Escape>", lambda _e: job.cancel.set())
            win.update_idletasks()
            try:
                px, py = parent.winfo_rootx(), parent.winfo_rooty()
                win.geometry(f"+{px + max(0, (parent.winfo_width() - win.winfo_width()) // 2)}+"
                             f"{py + max(0, (parent.winfo_height() - win.winfo_height()) // 3)}")
                win.grab_set()
            except tk.TclError:
                pass
            dlg.update(win=win, text=text, bar=bar, times=times, metric=metric, btn=btn, mode="determinate")
        d = dlg
        d["text"].configure(text=job.text)
        if job.total > 0:
            if d["mode"] != "determinate":
                d["bar"].stop()
                d["bar"].configure(mode="determinate")
                d["mode"] = "determinate"
            d["bar"].configure(maximum=job.total, value=job.done)
            eta = job.eta()
            d["times"].configure(text=f"step {job.done}/{job.total}   elapsed {fmt_s(job.elapsed)}   remaining "
                                      + (f"~{fmt_s(eta)}" if eta is not None else "estimating ..."))
        else:
            if d["mode"] != "indeterminate":
                d["bar"].configure(mode="indeterminate")
                d["bar"].start(15)
                d["mode"] = "indeterminate"
            d["times"].configure(text=f"elapsed {fmt_s(job.elapsed)}   remaining: unknown for this step")
        rate = job.done / job.elapsed if job.elapsed > 0 else 0.0
        d["metric"].configure(text=job.metric or (f"{rate:.2f} steps/s" if job.done else ""))
        if job.cancel.is_set():
            d["btn"].configure(state="disabled", text="Cancelling ...")
    except tk.TclError:
        pass


def _close(dlg: dict) -> None:
    win = dlg.get("win")
    if win is not None:
        try:
            win.grab_release()
            win.destroy()
        except tk.TclError:
            pass
    dlg["win"] = None
