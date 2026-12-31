# node_editor/node_help.py
"""The help window of a node: right-click a node > Help..., Ctrl+H, or the
Help menu. It shows, in the current language (see i18n.py):

  WHAT IT DOES      the function of the node: mathematics, logic, geometry, data
  DESIGN INTENT     why it is made this way and when to use it
  INPUT / OUTPUT PINS   every pin of THIS node (its live pin schema) with its
                    type and what it means
  DETAILED GUIDE    the node's HELP_TEXT, when it has one

The first parts come from locale/<lang>/nodes/<NODE_TYPE>.txt:

    [what]
    text ...
    [design]
    text ...
    [in value]                one section per input pin (its name, not label)
    text ...
    [out img_1, img_2]        several names, or a pattern: [out img_*]
    text ...

A node without such a file, or a pin without a section, is still listed with
what the program knows about it. tests/test_i18n.py checks that every
registered node and every pin is described in every language.
"""

from __future__ import annotations

import fnmatch
import re
import tkinter as tk
from tkinter import ttk

from node_editor import i18n
from node_editor.base_node import BaseNode

_SECTION = re.compile(r"\[(what|design|in|out)(?:\s+([^\]]+))?\]\s*$")
_WORDS = {
    "en": {"what": "WHAT IT DOES", "design": "DESIGN INTENT", "in": "INPUT PINS", "out": "OUTPUT PINS",
           "guide": "DETAILED GUIDE", "none": "(none)", "optional": "optional", "label": "shown as",
           "type": "node type"},
    "zh_TW": {"what": "功能", "design": "設計用意", "in": "輸入 PINS", "out": "輸出 PINS",
              "guide": "詳細說明", "none": "（無）", "optional": "可不接", "label": "節點上顯示為",
              "type": "節點型別"},
}
_cache: dict = {}


def parse_doc(text: str) -> dict:
    """{"what": str, "design": str, "in": [(patterns, str)], "out": [...]}"""
    doc: dict = {"what": "", "design": "", "in": [], "out": []}
    kind, names, lines = None, "", []

    def close():
        body = "\n".join(lines).strip()
        if kind in ("what", "design"):
            doc[kind] = body
        elif kind:
            doc[kind].append(([n.strip() for n in names.split(",")], body))

    for line in text.splitlines():
        m = _SECTION.match(line)
        if m:
            close()
            kind, names, lines = m.group(1), m.group(2) or "", []
        else:
            lines.append(line)
    close()
    return doc


def node_doc(node_type: str, lang: str) -> dict | None:
    key = (lang, node_type)
    if key not in _cache:
        try:
            _cache[key] = parse_doc((i18n.LOCALE_DIR / lang / "nodes" / f"{node_type}.txt").read_text(encoding="utf-8"))
        except OSError:
            _cache[key] = None
    return _cache[key]


def pin_text(doc: dict | None, direction: str, name: str) -> str:
    """Description of a pin: its own section first, then a pattern."""
    entries = doc[direction] if doc else []
    for names, body in entries:
        if name in names:
            return body
    for names, body in entries:
        if any(fnmatch.fnmatchcase(name, n) for n in names):
            return body
    return ""


def has_guide(node) -> bool:
    """Whether the node has a help text of its own (not only the automatic
    list of pins made by BaseNode.get_help_text)."""
    return bool(str(getattr(node, "HELP_TEXT", "") or "").strip()) \
        or type(node).get_help_text is not BaseNode.get_help_text


def node_help_lines(node, lang: str) -> list[tuple[str, str]]:
    """The whole help of a node: [(line, tag)]; tags: title, heading, pin, dim, ""."""
    words, doc = _WORDS[lang], node_doc(node.NODE_TYPE, lang) or node_doc(node.NODE_TYPE, "en")
    try:
        schema = node.get_pin_schema()
        pins = {"in": list(schema.inputs), "out": list(schema.outputs)}
    except Exception:
        pins = {"in": [], "out": []}
    out = [(node.DISPLAY_NAME, "title"), (f"{words['type']}: {node.NODE_TYPE}", "dim"), ("", "")]
    what = doc["what"] if doc else (type(node).__doc__ or "").strip().split("\n\n")[0]
    for key, body in (("what", what), ("design", doc["design"] if doc else "")):
        if body:
            out += [(words[key], "heading")] + [(line, "") for line in body.split("\n")] + [("", "")]
    for direction in ("in", "out"):
        out.append((words[direction], "heading"))
        if not pins[direction]:
            out += [(words["none"], "dim"), ("", "")]
        for pin in pins[direction]:
            facts = [pin.type.name]
            if direction == "in" and pin.optional:
                facts.append(words["optional"])
            if pin.label and pin.label != pin.name:
                facts.append(f"{words['label']} \"{pin.label}\"")
            out.append((f"{pin.name}  ({', '.join(facts)})", "pin"))
            body = pin_text(doc, direction, pin.name)
            out += [("    " + line, "") for line in body.split("\n") if body] + [("", "")]
    if has_guide(node):
        try:
            text = str(node.get_help_text() or "")
        except Exception:
            text = str(getattr(node, "HELP_TEXT", "") or "")
        if text.strip():
            out += [(words["guide"], "heading"), ("", "")]
            out += i18n.help_lines(i18n.tr_help(text, node.NODE_TYPE, lang))
    return out


def show_node_help(parent, node) -> tk.Toplevel:
    """Open the help window of `node` (not modal; one window per node type,
    raised when it is open already)."""
    top = parent.winfo_toplevel()
    root = top.nametowidget(".")
    windows = root.__dict__.setdefault("_node_help_windows", {})
    win = windows.get(node.NODE_TYPE)
    if win is not None and win.winfo_exists():
        win.deiconify()
        win.lift()
        win.focus_set()
        return win

    win = tk.Toplevel(top)
    windows[node.NODE_TYPE] = win
    win.title(f"{node.DISPLAY_NAME} - Help")
    scale = max(1.0, win.winfo_fpixels("1i") / 96.0)
    w = min(int(760 * scale), win.winfo_screenwidth() - 80)
    h = min(int(680 * scale), win.winfo_screenheight() - 140)
    x = min(max(0, win.winfo_pointerx() + 16), win.winfo_screenwidth() - w - 20)
    y = min(max(0, win.winfo_pointery() - 60), win.winfo_screenheight() - h - 90)
    win.geometry(f"{w}x{h}+{x}+{y}")

    bar = tk.Frame(win, padx=8, pady=4)
    bar.pack(fill="x")
    var = i18n.language_var(win)
    win._language_var = var
    win.bind("<Destroy>", lambda e: i18n.remove_listener(var.set) if e.widget is win else None)
    for code, label in i18n.LANGUAGES.items():
        tk.Radiobutton(bar, text=label, value=code, variable=var, font=(i18n.font_family("Arial", "zh_TW"), 9),
                       command=lambda: i18n.set_language(var.get())).pack(side="left")
    tk.Button(bar, text="Close", font=("Arial", 9), command=win.destroy).pack(side="right")

    body = tk.Frame(win)
    body.pack(fill="both", expand=True)
    txt = tk.Text(body, font=("Consolas", 10), bg="#fbfbfb", fg="#222222", wrap="word", relief="flat",
                  padx=12, pady=8, width=40, height=10, cursor="arrow")
    bars = ttk.Scrollbar(body, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=bars.set)
    bars.pack(side="right", fill="y")
    txt.pack(side="left", fill="both", expand=True)
    win.update_idletasks()
    # The lines are read once per language: the window stays right after the
    # node is deleted.
    pages = {code: node_help_lines(node, code) for code in i18n.LANGUAGES}
    i18n.HelpView(txt, pages.__getitem__)
    txt.configure(state="disabled")

    def jump(key):
        heading = (_WORDS[i18n.language()][key], "heading")
        lines = pages[i18n.language()]
        if heading in lines:
            txt._help_view.show_line(lines.index(heading))

    buttons = [("Function", "what"), ("Input pins", "in"), ("Output pins", "out")]
    if has_guide(node):
        buttons.append(("Detailed guide", "guide"))
    for label, key in reversed(buttons):
        tk.Button(bar, text=label, font=("Arial", 9), command=lambda k=key: jump(k)).pack(side="right", padx=2)
    win._help_text = txt
    win.bind("<Escape>", lambda _e: win.destroy())
    txt.focus_set()
    return win
