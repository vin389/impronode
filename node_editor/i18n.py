# node_editor/i18n.py
"""Language of the tooltips and the help texts (nothing else).

    from node_editor.i18n import set_language, tr_tooltip, insert_help

WHAT IS TRANSLATED. Only explanatory text: tooltips, the inspectors' Help
pop-ups and the node help window (node_help.py). Node names, pin names,
labels, buttons and messages stay English in every language: they are
identifiers, like variable names, and project files depend on some of them.

THE SOURCE CODE STAYS ENGLISH. A node writes its tooltips and its HELP_TEXT in
English, as always. The translation is looked up when the text is SHOWN, so
switching takes effect at once, and a text without a translation simply shows
in English.

FILES (all UTF-8), <lang> = zh_TW, ...:
  locale/<lang>/tooltips.json     {"exact":     {english: translation},
                                   "templates": {english with {0} {1}: translation}}
                                  templates are for tooltips made with values
                                  (f-strings); {0} {1} ... match any text.
  locale/<lang>/help/<name>.txt   translation of a HELP_TEXT; <name> is the
                                  NODE_TYPE. The first line, "#source: <hash>",
                                  says which English text it translates. When the
                                  English has changed since, the translation is
                                  still shown, with a note on top.
  locale/<lang>/nodes/<name>.txt  the node's description and pins (also for en),
                                  see node_help.py.
tests/test_i18n.py lists what is missing or out of date.

The choice is remembered per user in ~/.impronode/settings.json ("language").
"""

from __future__ import annotations

import hashlib
import json
import re
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path

from node_editor import tooltip as _tooltip

LANGUAGES = {"en": "English", "zh_TW": "繁體中文"}
DEFAULT = "en"
LOCALE_DIR = Path(__file__).resolve().parent / "locale"

# Fonts that contain the characters of the language ("" = the caller's font).
_FONTS = {"zh_TW": "Microsoft JhengHei UI"}


# ── the current language ──────────────────────────────────────────────────

def _load_language() -> str:
    lang = _tooltip.read_settings().get("language", DEFAULT)
    return lang if lang in LANGUAGES else DEFAULT


_language = _load_language()
_listeners: list = []


def language() -> str:
    return _language


def set_language(lang: str, save: bool = True) -> None:
    """Switch the tooltips and help texts; open help windows follow at once."""
    global _language
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language: {lang!r}")
    _language = lang
    if save:
        _tooltip.write_setting("language", lang)
    for fn in list(_listeners):
        try:
            fn(lang)
        except (tk.TclError, RuntimeError):         # its widget / variable is gone
            remove_listener(fn)


def on_language_changed(fn) -> None:
    _listeners.append(fn)


def remove_listener(fn) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


def language_var(master) -> tk.StringVar:
    """A StringVar that follows the language (for radio buttons / menus:
    command=lambda: set_language(var.get()))."""
    var = tk.StringVar(master=master, value=_language)
    on_language_changed(var.set)
    return var


def font_family(fallback: str, lang: str | None = None) -> str:
    return _FONTS.get(lang or _language) or fallback


# ── tooltips ──────────────────────────────────────────────────────────────

_catalogs: dict = {}


def _template_regex(template: str) -> re.Pattern:
    parts = re.split(r"\{(\d+)\}", template)
    return re.compile("".join(f"(?P<v{p}>.*?)" if k % 2 else re.escape(p) for k, p in enumerate(parts)), re.S)


def _catalog(lang: str) -> dict:
    cat = _catalogs.get(lang)
    if cat is None:
        try:
            data = json.loads((LOCALE_DIR / lang / "tooltips.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        # The most specific template (the longest fixed text) is tried first.
        templates = sorted(data.get("templates", {}).items(), key=lambda kv: -len(re.sub(r"\{\d+\}", "", kv[0])))
        cat = _catalogs[lang] = {"exact": data.get("exact", {}),
                                 "templates": [(_template_regex(en), text) for en, text in templates]}
    return cat


def tr_tooltip(text: str, lang: str | None = None) -> str:
    """The tooltip in the current language, else the English text itself."""
    lang = lang or _language
    if lang == DEFAULT:
        return text
    cat = _catalog(lang)
    found = cat["exact"].get(text) or cat["exact"].get(text.strip())
    if found:
        return found
    for regex, translation in cat["templates"]:
        m = regex.fullmatch(text)
        if m:
            return re.sub(r"\{(\d+)\}", lambda g: m.group(f"v{g.group(1)}"), translation)
    return text


# ── help texts ────────────────────────────────────────────────────────────

_STALE_NOTE = {"zh_TW": "（註：英文說明在翻譯之後又更新過，若有出入請以英文版為準。）"}
_help_cache: dict = {}


def source_hash(text: str) -> str:
    """Identifies the English text a translation was made from (blank space
    at line ends and around the text does not count)."""
    body = "\n".join(line.rstrip() for line in text.strip().splitlines())
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]


def _read_help(name: str, lang: str) -> tuple[str, str] | None:
    """(hash of the English source, translation) or None."""
    key = (lang, name)
    if key not in _help_cache:
        try:
            head, _, body = (LOCALE_DIR / lang / "help" / f"{name}.txt").read_text(encoding="utf-8").partition("\n")
            _help_cache[key] = (head.removeprefix("#source:").strip(), body.strip())
        except OSError:
            _help_cache[key] = None
    return _help_cache[key]


def tr_help(text: str, name: str, lang: str | None = None) -> str:
    """HELP_TEXT `text` of node type `name` in the current language, else the
    English text itself."""
    lang = lang or _language
    if lang == DEFAULT:
        return text
    found = _read_help(name, lang)
    if found is None:
        return text
    source, body = found
    return body if source == source_hash(text) else f"{_STALE_NOTE.get(lang, '')}\n\n{body}".strip()


# ── line wrapping that knows Chinese ──────────────────────────────────────
# textwrap and Tk's wrap="word" break lines at spaces only, so a Chinese
# sentence would run on (or leave half a line empty). Chinese may break between
# any two characters, except before a closing or after an opening punctuation.

_WIDE = r"\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe4f\uff00-\uff60\uffe0-\uffe6"
_TOKEN = re.compile(rf"\s+|[「『（《〈【]*[{_WIDE}][，。、；：？！）」』》〉】…％]*|[^\s{_WIDE}]+[，。、；：？！）」』》〉】…％]*")
_BULLET = re.compile(r"\s*(?:(?:[-*•·]|\d+[.)]|\([0-9a-z]\))\s+)?")
_WIDE_CHAR = re.compile(rf"[{_WIDE}]")


def columns(text: str) -> int:
    """Width in columns of a fixed-pitch font: Chinese characters take two."""
    return len(text) + len(_WIDE_CHAR.findall(text))


def wrap_line(line: str, width: float, measure=columns) -> list[str]:
    """Break one line to `width`; continuation lines are indented as far as the
    text after the bullet / number."""
    if measure(line) <= width:
        return [line]
    lead = _BULLET.match(line).group(0)
    indent = " " * len(lead)
    if measure(indent) > width / 2:
        indent = ""
    out, cur, used = [], lead, measure(lead)
    for tok in _TOKEN.findall(line[len(lead):]):
        w = measure(tok)
        if used + w > width and cur.strip():
            out.append(cur.rstrip())
            cur, used = indent, measure(indent)
            if tok.isspace():
                continue
        cur, used = cur + tok, used + w
    if cur.strip():
        out.append(cur.rstrip())
    return out


def wrap_text(text: str, width: float, measure=columns) -> str:
    return "\n".join("\n".join(wrap_line(line, width, measure)) for line in text.split("\n"))


# ── help in a Text widget ─────────────────────────────────────────────────

class HelpView:
    """Fills a tk.Text with a help text and keeps it in the current language:
    it is written again when the language or (for Chinese) the width changes,
    keeping the reader's place.

    content(lang) -> [(line, tag or "")]: the lines of the text."""

    def __init__(self, txt: tk.Text, content):
        self._txt, self._content = txt, content
        self._font0 = str(txt.cget("font"))
        self._starts: list[int] = [1]                # first display line of each source line
        self._width, self._after = 0, None
        self._render()
        on_language_changed(self._on_language)
        txt.bind("<Configure>", self._on_configure, add="+")
        txt.bind("<Destroy>", self._on_destroy, add="+")
        txt._help_view = self

    def _on_language(self, _lang) -> None:
        self._render()

    def _on_destroy(self, _e=None) -> None:
        remove_listener(self._on_language)

    def _on_configure(self, event) -> None:
        if _language == DEFAULT or event.width == self._width:
            return                                    # Tk wraps English itself
        if self._after is not None:
            self._txt.after_cancel(self._after)
        self._after = self._txt.after(60, self._rewrap)

    def _rewrap(self) -> None:
        self._after = None
        try:
            self._render()
        except tk.TclError:
            pass

    def top_line(self) -> int:
        """Index of the source line at the top of the window."""
        top = int(self._txt.index("@0,0").split(".")[0])
        k = 0
        while k + 1 < len(self._starts) and self._starts[k + 1] <= top:
            k += 1
        return k

    def show_line(self, k: int) -> None:
        if self._starts:
            self._txt.yview(f"{self._starts[min(k, len(self._starts) - 1)]}.0")

    def _render(self) -> None:
        txt = self._txt
        keep = self.top_line()
        lang = _language
        base = tkfont.Font(root=txt, font=self._font0)
        actual = base.actual()
        family = font_family(actual["family"], lang)
        size = actual["size"] + (1 if lang != DEFAULT else 0)     # Chinese strokes need a little more room
        font = tkfont.Font(root=txt, family=family, size=size)
        bold = tkfont.Font(root=txt, family=family, size=size + 1, weight="bold")
        title = tkfont.Font(root=txt, family=family, size=size + 5, weight="bold")
        self._fonts = (font, bold, title)              # Tk drops a font nobody holds
        self._width = txt.winfo_width() if txt.winfo_width() > 1 else txt.winfo_reqwidth()
        room = self._width - 2 * int(str(txt.cget("padx"))) - 14
        cache: dict = {}

        def measure(s: str) -> int:
            if s not in cache:
                cache[s] = font.measure(s)
            return cache[s]

        state = str(txt.cget("state"))
        txt.configure(state="normal", font=font)
        txt.tag_configure("heading", font=bold, foreground="#1f4e8c")
        txt.tag_configure("title", font=title, foreground="#1f4e8c")
        txt.tag_configure("pin", font=bold)
        txt.tag_configure("dim", foreground="#777777")
        txt.delete("1.0", "end")
        self._starts, row, pieces = [], 1, []
        for line, tag in self._content(lang):
            shown = [line] if lang == DEFAULT or tag in ("title", "heading") else wrap_line(line, room, measure)
            self._starts.append(row)
            for part in shown:
                pieces += [part + "\n", tag]
            row += len(shown)
        if pieces:
            txt.insert("1.0", *pieces)
        txt.delete("end-1c")
        txt.configure(state=state)
        self.show_line(keep)


_HEADINGS = re.compile(r"\d+\. [A-Z][A-Z ]|[A-Z][A-Z0-9 /&,'()\-]{3,}[^a-z]*$")


def help_lines(text: str) -> list[tuple[str, str]]:
    """[(line, tag)] of a HELP_TEXT; its headings are the lines in capitals and
    the numbered ones ("4. READING THE PLOTS")."""
    return [(line, "heading" if _HEADINGS.match(line) else "") for line in text.strip("\n").split("\n")]


def insert_help(txt: tk.Text, text: str, name: str) -> None:
    """Show HELP_TEXT `text` of node type `name` in `txt`, in the current
    language, following later changes of the language."""
    HelpView(txt, lambda lang: help_lines(tr_help(text, name, lang)))
