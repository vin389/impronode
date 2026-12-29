# node_editor/tracking_ui.py
"""Small Tk helpers shared by the Surface Mesh Tracker, Camera Motion
Correction and Time Resample inspectors: labelled entries with tooltips, a
pin table with tooltips (pins on the canvas have none), and a zoom / pan
image view."""

from __future__ import annotations

import tkinter as tk

import cv2
import numpy as np

from node_editor.tooltip import add_tooltip


class Form:
    """Grid of 'label  entry' rows in `parent`; every label and entry gets the tooltip."""

    def __init__(self, parent: tk.Widget, label_width: int = 16):
        self.parent = parent
        self.row = 0
        self.label_width = label_width

    def section(self, text: str, tip: str = "") -> tk.Label:
        lb = tk.Label(self.parent, text=text, font=("Arial", 9, "bold"), anchor="w")
        lb.grid(row=self.row, column=0, columnspan=3, sticky="w", pady=(6, 1))
        if tip:
            add_tooltip(lb, tip)
        self.row += 1
        return lb

    def entry(self, label: str, var: tk.Variable, tip: str, width: int = 14, on_enter=None) -> tk.Entry:
        lb = tk.Label(self.parent, text=label, font=("Arial", 8), anchor="w", width=self.label_width)
        lb.grid(row=self.row, column=0, sticky="w")
        e = tk.Entry(self.parent, textvariable=var, width=width, font=("Arial", 9))
        e.grid(row=self.row, column=1, columnspan=2, sticky="we", pady=1)
        if on_enter is not None:
            e.bind("<Return>", lambda _e: on_enter())
        add_tooltip(lb, tip)
        add_tooltip(e, tip)
        self.row += 1
        return e

    def combo(self, label: str, var: tk.StringVar, values, tip: str, on_change=None):
        from tkinter import ttk
        lb = tk.Label(self.parent, text=label, font=("Arial", 8), anchor="w", width=self.label_width)
        lb.grid(row=self.row, column=0, sticky="w")
        cb = ttk.Combobox(self.parent, textvariable=var, values=list(values), width=12, state="readonly")
        cb.grid(row=self.row, column=1, columnspan=2, sticky="w", pady=1)
        if on_change is not None:
            cb.bind("<<ComboboxSelected>>", lambda _e: on_change())
        add_tooltip(lb, tip)
        add_tooltip(cb, tip)
        self.row += 1
        return cb

    def check(self, text: str, var: tk.BooleanVar, tip: str, command=None) -> tk.Checkbutton:
        cb = tk.Checkbutton(self.parent, text=text, variable=var, font=("Arial", 8), command=command)
        cb.grid(row=self.row, column=0, columnspan=3, sticky="w")
        add_tooltip(cb, tip)
        self.row += 1
        return cb

    def text(self, var: tk.StringVar, tip: str, height: int = 3, width: int = 46) -> tk.Text:
        t = tk.Text(self.parent, height=height, width=width, font=("Consolas", 8), wrap="none")
        t.insert("1.0", var.get())
        t.grid(row=self.row, column=0, columnspan=3, sticky="we")
        t.bind("<FocusOut>", lambda _e: var.set(t.get("1.0", "end").strip()))
        add_tooltip(t, tip)
        self.row += 1
        return t

    def buttons(self, specs) -> list[tk.Button]:
        """specs: [(text, command, tip), ...] in one row."""
        bar = tk.Frame(self.parent)
        bar.grid(row=self.row, column=0, columnspan=3, sticky="w", pady=3)
        out = []
        for text, cmd, tip in specs:
            b = tk.Button(bar, text=text, command=cmd, font=("Arial", 8))
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)
            out.append(b)
        self.row += 1
        return out

    def info(self, var: tk.StringVar, tip: str, wrap: int = 360) -> tk.Label:
        lb = tk.Label(self.parent, textvariable=var, font=("Consolas", 8), justify="left", anchor="w",
                      wraplength=wrap, fg="#334466")
        lb.grid(row=self.row, column=0, columnspan=3, sticky="we")
        add_tooltip(lb, tip)
        self.row += 1
        return lb


def pin_table(parent: tk.Widget, pins: list[tuple[str, str, str]], title: str = "Pins") -> tk.Frame:
    """pins: [(direction 'in'/'out', label, tooltip)]. A small table of the
    node's pins, each row with its tooltip (the pins on the canvas have none)."""
    fr = tk.LabelFrame(parent, text=title, font=("Arial", 8, "bold"))
    for i, (d, label, tip) in enumerate(pins):
        a = tk.Label(fr, text="in  ->" if d == "in" else "out <-", font=("Consolas", 8),
                     fg="#2255aa" if d == "in" else "#aa5522")
        b = tk.Label(fr, text=label, font=("Consolas", 8, "bold"), anchor="w")
        a.grid(row=i, column=0, sticky="w")
        b.grid(row=i, column=1, sticky="w")
        add_tooltip(a, tip)
        add_tooltip(b, tip)
    return fr


class ZoomView:
    """Canvas showing a large grey image: wheel = zoom at the mouse, drag with
    the middle button (or Shift + left) = pan, 'f' / double middle click = fit.
    Overlays are drawn by draw_overlay(view) after each redraw; view.to_canvas
    / view.to_image convert coordinates. on_click(x, y, event) /
    on_right(x, y, event) get image coordinates."""

    def __init__(self, parent: tk.Widget, width: int = 560, height: int = 620, draw_overlay=None,
                 on_click=None, on_right=None, on_double=None):
        self.canvas = tk.Canvas(parent, width=width, height=height, bg="#202020", highlightthickness=0)
        self.img = None
        self.scale = 1.0
        self.cx = self.cy = 0.0
        self.draw_overlay = draw_overlay
        self.on_click, self.on_right, self.on_double = on_click, on_right, on_double
        self._photo = None
        self._pan = None
        c = self.canvas
        c.bind("<Configure>", lambda _e: self.redraw())
        c.bind("<MouseWheel>", self._wheel)
        c.bind("<Button-4>", lambda e: self._wheel(e, 120))
        c.bind("<Button-5>", lambda e: self._wheel(e, -120))
        c.bind("<ButtonPress-2>", self._pan_start)
        c.bind("<B2-Motion>", self._pan_move)
        c.bind("<Double-Button-2>", lambda _e: self.fit())
        c.bind("<Shift-ButtonPress-1>", self._pan_start)
        c.bind("<Shift-B1-Motion>", self._pan_move)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Button-3>", self._right)
        c.bind("<Double-Button-1>", self._double)
        c.bind("f", lambda _e: self.fit())
        c.bind("<Enter>", lambda _e: c.focus_set())
        self._press = None
        c.bind("<ButtonPress-1>", self._press1)
        add_tooltip(c, "Image view. Mouse wheel: zoom at the mouse. Drag with the middle button (or Shift + left "
                       "drag): pan. Double middle click or key 'f': fit the whole image. Left click: the action of "
                       "the selected mode.")

    def set_image(self, img: np.ndarray | None, keep_view: bool = True) -> None:
        first = self.img is None or img is None or self.img.shape != getattr(img, "shape", None)
        self.img = img
        if first or not keep_view:
            self.fit()
        else:
            self.redraw()

    def fit(self) -> None:
        if self.img is None:
            self.redraw()
            return
        W, H = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        h, w = self.img.shape[:2]
        self.scale = min(W / w, H / h)
        self.cx, self.cy = w / 2, h / 2
        self.redraw()

    def show_box(self, x0, y0, x1, y1) -> None:
        W, H = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        self.scale = min(W / max(x1 - x0, 10), H / max(y1 - y0, 10))
        self.cx, self.cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.redraw()

    def to_canvas(self, x, y):
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        return (np.asarray(x) - self.cx) * self.scale + W / 2, (np.asarray(y) - self.cy) * self.scale + H / 2

    def to_image(self, u, v):
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        return (u - W / 2) / self.scale + self.cx, (v - H / 2) / self.scale + self.cy

    def redraw(self) -> None:
        c = self.canvas
        try:
            c.delete("all")
        except tk.TclError:
            return
        if self.img is None:
            c.create_text(10, 10, anchor="nw", fill="#dddddd", text="(no image)")
            return
        W, H = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        h, w = self.img.shape[:2]
        x0, y0 = self.to_image(0, 0)
        x1, y1 = self.to_image(W, H)
        ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        ix1, iy1 = min(w, int(np.ceil(x1)) + 1), min(h, int(np.ceil(y1)) + 1)
        if ix1 > ix0 and iy1 > iy0:
            crop = self.img[iy0:iy1, ix0:ix1]
            tw, th = max(1, int(round((ix1 - ix0) * self.scale))), max(1, int(round((iy1 - iy0) * self.scale)))
            interp = cv2.INTER_AREA if self.scale < 1 else cv2.INTER_NEAREST
            crop = cv2.resize(crop, (tw, th), interpolation=interp)
            ok, buf = cv2.imencode(".png", crop)
            if ok:
                self._photo = tk.PhotoImage(data=buf.tobytes())
                u, v = self.to_canvas(ix0 - 0.5, iy0 - 0.5)
                c.create_image(float(u), float(v), anchor="nw", image=self._photo)
        if self.draw_overlay is not None:
            self.draw_overlay(self)

    def _wheel(self, e, delta=None):
        if self.img is None:
            return
        d = delta if delta is not None else e.delta
        f = 1.25 if d > 0 else 0.8
        x, y = self.to_image(e.x, e.y)
        self.scale = float(np.clip(self.scale * f, 0.02, 40))
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.cx, self.cy = x - (e.x - W / 2) / self.scale, y - (e.y - H / 2) / self.scale
        self.redraw()

    def _pan_start(self, e):
        self._pan = (e.x, e.y, self.cx, self.cy)

    def _pan_move(self, e):
        if self._pan is None:
            return
        x, y, cx, cy = self._pan
        self.cx, self.cy = cx - (e.x - x) / self.scale, cy - (e.y - y) / self.scale
        self.redraw()

    def _press1(self, e):
        self._press = (e.x, e.y, bool(e.state & 0x0001))

    def _release(self, e):
        p, self._press, self._pan = self._press, None, None
        if p is None or p[2]:
            return                                     # a Shift-drag pan
        if abs(e.x - p[0]) > 3 or abs(e.y - p[1]) > 3:
            return
        if self.on_click is not None and self.img is not None:
            x, y = self.to_image(e.x, e.y)
            self.on_click(x, y, e)

    def _right(self, e):
        if self.on_right is not None and self.img is not None:
            x, y = self.to_image(e.x, e.y)
            self.on_right(x, y, e)

    def _double(self, e):
        if self.on_double is not None and self.img is not None:
            x, y = self.to_image(e.x, e.y)
            self.on_double(x, y, e)
