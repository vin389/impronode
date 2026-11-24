"""
Frame-interval text, as typed by the user (no Tk):

    2                       2 s            (no unit = seconds = an INTERVAL)
    2 s   0.5sec   40 ms    an interval in s / ms
    59.94 fps   30 Hz       a frame RATE; interval = 1 / rate
    60000/1001 fps          any arithmetic: numbers (1.5, 2e-3), + - * /,
    (90000-30000)/(2000-1000+1) fps     parentheses and unary minus

parse_interval(text) -> interval in seconds (float > 0), or ValueError with
a message for the user. Empty text -> ValueError("empty").
describe_interval(seconds) -> "0.0166833 s  (59.94 fps)" for the label next
to the entry box.

No eval(): a small recursive-descent parser.
"""

from __future__ import annotations

import math
import re

# unit -> (kind, factor): an interval is value * factor seconds; a rate is
# value * factor frames per second.
_UNITS = {
    "s": ("interval", 1.0), "sec": ("interval", 1.0), "secs": ("interval", 1.0),
    "second": ("interval", 1.0), "seconds": ("interval", 1.0),
    "ms": ("interval", 1e-3),
    "fps": ("rate", 1.0), "hz": ("rate", 1.0),
}
_UNIT_RE = re.compile(r"([A-Za-z]+)\s*$")
_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(\S))")


class _Expr:
    """Float expression: + - * / ( ) and unary +/-."""

    def __init__(self, text: str):
        self.toks: list = []
        pos = 0
        for m in _TOKEN.finditer(text):
            pos = m.end()
            num, op = m.groups()
            if num is not None:
                self.toks.append(float(num))
            elif op is not None:
                if op not in "+-*/()":
                    raise ValueError(f"'{op}' is not allowed (numbers, + - * / and parentheses only)")
                self.toks.append(op)
        if text[pos:].strip():
            raise ValueError(f"cannot read '{text[pos:].strip()}'")
        self.i = 0

    def parse(self) -> float:
        if not self.toks:
            raise ValueError("a number is missing")
        v = self._sum()
        if self.i != len(self.toks):
            raise ValueError(f"unexpected '{self.toks[self.i]}'")
        return v

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _sum(self) -> float:
        v = self._prod()
        while self._peek() in ("+", "-"):
            op = self.toks[self.i]
            self.i += 1
            w = self._prod()
            v = v + w if op == "+" else v - w
        return v

    def _prod(self) -> float:
        v = self._unary()
        while self._peek() in ("*", "/"):
            op = self.toks[self.i]
            self.i += 1
            w = self._unary()
            if op == "*":
                v *= w
            else:
                if w == 0:
                    raise ValueError("division by zero")
                v /= w
        return v

    def _unary(self) -> float:
        t = self._peek()
        if t in ("-", "+"):
            self.i += 1
            v = self._unary()
            return -v if t == "-" else v
        if t == "(":
            self.i += 1
            v = self._sum()
            if self._peek() != ")":
                raise ValueError("')' is missing")
            self.i += 1
            return v
        if isinstance(t, float):
            self.i += 1
            return t
        raise ValueError("a number is missing" if t is None else f"unexpected '{t}'")


def parse_interval(text: str) -> float:
    """Frame interval in seconds from the user's text (see module docstring)."""
    s = (text or "").strip()
    if not s:
        raise ValueError("empty")
    kind, factor = "interval", 1.0
    m = _UNIT_RE.search(s)
    if m:
        unit = m.group(1).lower()
        if unit not in _UNITS:
            raise ValueError(f"unknown unit '{m.group(1)}' (use s, ms, fps or Hz)")
        kind, factor = _UNITS[unit]
        s = s[:m.start()]
    value = _Expr(s).parse() * factor
    if not math.isfinite(value) or value <= 0:
        raise ValueError("must be a positive number")
    interval = value if kind == "interval" else 1.0 / value
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("must be a positive number")
    return interval


def try_parse_interval(text: str) -> float | None:
    try:
        return parse_interval(text)
    except ValueError:
        return None


def describe_interval(seconds: float | None) -> str:
    """Text for the label next to an interval entry box."""
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        return "---"
    return f"= {seconds:.7g} s  ({1.0 / seconds:.6g} fps)"


def format_interval(seconds: float) -> str:
    """Text to put INTO an entry box for a known interval: '2 s', or the rate
    for short (video) intervals, which users usually think of in fps."""
    if seconds < 0.5:
        return f"{1.0 / seconds:.6g} fps"
    return f"{seconds:.6g} s"
