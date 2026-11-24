# node_editor/video_frame_dialog.py
"""
A small modal dialog to choose ONE frame of a video as an image:

    k = ask_video_frame(parent, "D:/clips/cam1.mp4", initial=120)   # None = cancelled

It shows the frame in an image display (fitted to the window), a frame
number box (Enter; simple arithmetic like '30*60' is accepted) and a slider;
the display follows them at once. Left / Right step one frame, Page Up /
Page Down ten. 'Set' returns the frame index (0-based).

Frames are read exactly (VideoFrameReader: a jump is verified, or decoded in
order) on a worker thread, so the dialog stays responsive while a far frame
is decoded; while the slider moves, only the latest requested frame is read.
The shared UI reader of chessboard_detect is used, so the video is indexed
in the background once and later jumps are fast.
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageTk

from node_editor.interval_text import _Expr
from node_editor.tooltip import add_tooltip

POLL_MS = 60


def parse_frame_number(text: str, count: int) -> int:
    """Frame number typed by the user: an integer or arithmetic ('30*60'),
    clamped to 0 .. count-1. ValueError when it cannot be read."""
    v = _Expr(str(text)).parse()
    k = int(round(v))
    return max(0, min(k, max(0, count - 1)))


class VideoFrameDialog:
    def __init__(self, parent, video: str, initial: int = 0, reader=None, title: str = "Choose a video frame"):
        if reader is None:
            from node_editor.chessboard_detect import ui_video_reader
            reader = ui_video_reader(video)
        if reader is None:
            raise IOError(f"Cannot open the video:\n{video}")
        self.reader = reader
        self.result: int | None = None
        self._want = None            # frame index requested last
        self._shown = None           # frame index on display
        self._busy = False
        self._img = None             # RGB array on display
        self._photo = None
        self._closed = False

        win = self.win = tk.Toplevel(parent)
        win.title(f"{title} -- {os.path.basename(video)}")
        win.transient(parent)
        w0 = max(480, min(1100, int(win.winfo_screenwidth() * 0.6)))
        win.geometry(f"{w0}x{int(w0 * 0.72)}")
        win.minsize(360, 300)
        self.canvas = tk.Canvas(win, bg="#1b1b24", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render())
        add_tooltip(self.canvas, "The chosen frame of the video (the whole frame, fitted to the window).")

        row = tk.Frame(win, padx=8, pady=4)
        row.pack(fill="x")
        lbl = tk.Label(row, text="frame", font=("Arial", 9))
        lbl.pack(side="left")
        self.var = tk.StringVar(value=str(int(initial)))
        ent = tk.Entry(row, textvariable=self.var, width=9, justify="right")
        ent.pack(side="left", padx=(4, 6))
        ent.bind("<Return>", lambda _e: self._on_entry())
        ent.bind("<FocusOut>", lambda _e: self._on_entry())
        tip = ("Frame number (0 = the first frame). Enter shows it; arithmetic is allowed, e.g. '30*60' = "
               "1 min at 30 fps. Left / Right = one frame, Page Up / Down = ten.")
        add_tooltip(lbl, tip)
        add_tooltip(ent, tip)
        self.scale_var = tk.IntVar(value=int(initial))
        self.scale = tk.Scale(row, from_=0, to=max(0, self._count() - 1), orient=tk.HORIZONTAL, showvalue=False,
                              variable=self.scale_var, command=self._on_scale)
        self.scale.pack(side="left", fill="x", expand=True)
        add_tooltip(self.scale, "Drag to choose the frame; the display follows at once.")

        row2 = tk.Frame(win, padx=8, pady=(0))
        row2.pack(fill="x", pady=(0, 8))
        self.info = tk.StringVar()
        tk.Label(row2, textvariable=self.info, font=("Consolas", 8), fg="#555555", anchor="w").pack(
            side="left", fill="x", expand=True)
        b = tk.Button(row2, text="Cancel", width=9, command=self._cancel)
        b.pack(side="right")
        add_tooltip(b, "Close without changing the image.")
        b = tk.Button(row2, text="Set", width=9, font=("Arial", 9, "bold"), command=self._set)
        b.pack(side="right", padx=(0, 6))
        add_tooltip(b, "Use the shown frame as the image.")

        win.protocol("WM_DELETE_WINDOW", self._cancel)
        win.bind("<Escape>", lambda _e: self._cancel())
        for seq, d in (("<Left>", -1), ("<Right>", 1), ("<Prior>", -10), ("<Next>", 10)):
            win.bind(seq, lambda e, d=d: None if e.widget is ent else self._step(d))
        self._request(int(initial))
        self._poll()
        win.update_idletasks()
        try:
            px, py = parent.winfo_rootx(), parent.winfo_rooty()
            win.geometry(f"+{px + max(0, (parent.winfo_width() - win.winfo_width()) // 2)}+"
                         f"{py + max(0, (parent.winfo_height() - win.winfo_height()) // 4)}")
            win.grab_set()
        except tk.TclError:
            pass
        self.scale.focus_set()

    # ── frame selection ───────────────────────────────────────────────
    def _count(self) -> int:
        return max(1, int(self.reader.count_known() or 1))

    def _on_entry(self) -> None:
        try:
            k = parse_frame_number(self.var.get(), self._count())
        except ValueError as e:
            self.info.set(f"frame number: {e}")
            return
        self._request(k)

    def _on_scale(self, _v) -> None:
        self._request(int(self.scale_var.get()))

    def _step(self, d: int) -> None:
        base = self._want if self._want is not None else 0
        self._request(max(0, min(self._count() - 1, base + d)))

    def _request(self, k: int) -> None:
        k = max(0, min(int(k), self._count() - 1))
        self._want = k
        if self.var.get().strip() != str(k):
            self.var.set(str(k))
        if int(self.scale_var.get()) != k:
            self.scale_var.set(k)
        if not self._busy:
            self._start_read(k)

    def _start_read(self, k: int) -> None:
        self._busy = True
        self._reading = k

        def work():
            try:
                img = self.reader.read(k)
            except Exception:                            # shown as 'cannot read'
                img = None
            self._done = (k, img)
        self._done = None
        threading.Thread(target=work, daemon=True, name="video-frame-dialog").start()

    def _poll(self) -> None:
        if self._closed:
            return
        if self._busy and self._done is not None:
            k, img = self._done
            self._busy = False
            if img is not None:
                self._img, self._shown = np.asarray(img), k
                self._render()
            elif k == self._want:
                self._shown = None
                self._img = None
                self._render(f"frame {k}: cannot be read (past the end?)")
            if self._want is not None and self._want != k:
                self._start_read(self._want)            # the slider moved on meanwhile
        try:
            n = self._count()
            if int(float(self.scale.cget("to"))) != n - 1:
                self.scale.configure(to=n - 1)
        except tk.TclError:
            return
        self._update_info()
        try:
            self.win.after(POLL_MS, self._poll)
        except tk.TclError:
            pass

    def _update_info(self) -> None:
        r = self.reader
        n = self._count()
        k = self._shown
        exact = "" if r.frame_count is not None else " (container's number; counting ...)"
        parts = [f"frame {k} of 0..{n - 1}{exact}" if k is not None else f"frame - of 0..{n - 1}{exact}"]
        if k is not None and getattr(r, "fps", 0):
            t = r.time_of(k) if hasattr(r, "time_of") else None
            parts.append(f"t = {(t if t is not None else k / r.fps):.3f} s")
        if k is not None and self._img is not None:
            parts.append(f"{self._img.shape[1]} x {self._img.shape[0]}")
        if self._busy:
            parts.append(f"reading frame {self._reading} ...")
        if not r.index_ready and r.index_error is None and not r.index_stopped:
            parts.append(f"indexing video {100 * r.index_progress:.0f} %")
        self.info.set("   ".join(parts))

    # ── display ───────────────────────────────────────────────────────
    def _render(self, msg: str | None = None) -> None:
        c = self.canvas
        try:
            W, H = c.winfo_width(), c.winfo_height()
        except tk.TclError:
            return
        c.delete("all")
        if self._img is None or W < 10 or H < 10:
            c.create_text(W / 2, H / 2, fill="#bbbbbb", text=msg or "reading ...")
            return
        a = self._img
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        h, w = a.shape[:2]
        s = min(W / w, H / h)
        pil = Image.fromarray(a).resize((max(1, int(w * s)), max(1, int(h * s))),
                                        Image.BILINEAR if s < 1 else Image.NEAREST)
        self._photo = ImageTk.PhotoImage(pil)
        c.create_image(W / 2, H / 2, image=self._photo, anchor="center")

    # ── close ─────────────────────────────────────────────────────────
    def _set(self) -> None:
        if self._shown is None or self._shown != self._want:
            messagebox.showinfo("Choose a video frame", "Wait until the frame is shown, then press Set.",
                                parent=self.win)
            return
        self.result = int(self._shown)
        self._close()

    def _cancel(self) -> None:
        self.result = None
        self._close()

    def _close(self) -> None:
        self._closed = True
        try:
            self.win.grab_release()
            self.win.destroy()
        except tk.TclError:
            pass


def ask_video_frame(parent, video: str, initial: int = 0, reader=None) -> int | None:
    """Show the dialog and wait; the chosen frame index, or None."""
    dlg = VideoFrameDialog(parent, video, initial, reader=reader)
    parent.wait_window(dlg.win)
    return dlg.result
