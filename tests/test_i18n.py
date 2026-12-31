"""Tooltips and help texts in several languages (i18n.py, node_help.py).

The completeness tests fail when a tooltip, a help text, a node or a pin was
added or changed in English only; the message says what to add and where
(CONVENTIONS.md, "Tooltips and help in several languages")."""

import ast
import gc
import json
import re
import tkinter as tk
from pathlib import Path

import pytest

import node_editor
from node_editor import i18n, node_help, tooltip
from node_editor.node_registry import discover_nodes

PACKAGE = Path(node_editor.__file__).parent
OTHERS = [lang for lang in i18n.LANGUAGES if lang != i18n.DEFAULT]


@pytest.fixture(autouse=True)
def settings_file(tmp_path, monkeypatch):
    """Never touch the developer's own settings; always end in English."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"tooltips": True, "something": [1, 2]}), encoding="utf-8")
    monkeypatch.setattr(tooltip, "_SETTINGS", path)
    yield path
    i18n.set_language("en", save=False)


@pytest.fixture(scope="module")
def root():
    gc.collect()
    r = tk.Tk()
    r.geometry("900x600+40+40")
    yield r
    r.destroy()


@pytest.fixture(scope="module")
def classes():
    return [cls for entries in discover_nodes(str(PACKAGE / "nodes")).values() for _name, cls in entries]


@pytest.fixture(scope="module")
def nodes(root, classes):
    canvas = tk.Canvas(root)
    canvas.pack()
    return [cls(f"node_{k}", canvas) for k, cls in enumerate(classes)]


# ── completeness ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("lang", list(i18n.LANGUAGES))
def test_every_node_and_every_pin_is_described(nodes, lang):
    missing = []
    for node in nodes:
        doc = node_help.node_doc(node.NODE_TYPE, lang)
        if doc is None:
            missing.append(f"locale/{lang}/nodes/{node.NODE_TYPE}.txt")
            continue
        missing += [f"{node.NODE_TYPE}: [{key}]" for key in ("what", "design") if not doc[key]]
        schema = node.get_pin_schema()
        for direction, pins in (("in", schema.inputs), ("out", schema.outputs)):
            missing += [f"{node.NODE_TYPE}: [{direction} {p.name}]" for p in pins
                        if not node_help.pin_text(doc, direction, p.name)]
    assert not missing


@pytest.mark.parametrize("lang", OTHERS)
def test_every_help_text_is_translated_from_its_current_english(nodes, lang):
    problems = []
    for node in nodes:
        if not node_help.has_guide(node):
            continue
        english = node.get_help_text()
        found = i18n._read_help(node.NODE_TYPE, lang)
        if found is None:
            problems.append(f"{node.NODE_TYPE}: no locale/{lang}/help/{node.NODE_TYPE}.txt")
        elif found[0] != i18n.source_hash(english):
            problems.append(f"{node.NODE_TYPE}: the English help changed; update the translation, then its first "
                            f"line to '#source: {i18n.source_hash(english)}'")
        else:
            # Buttons jump to the numbered headings of the English text.
            problems += [f"{node.NODE_TYPE}: heading {h!r} must keep its English words"
                         for h in re.findall(r"^\d+\. [A-Z][A-Z ,'()-]+$", english, re.M) if "\n" + h not in found[1]]
    assert not problems


def _literal(expr):
    """Text of a string expression with {0} for each value, None if it is not one."""
    if isinstance(expr, ast.Constant):
        return expr.value if isinstance(expr.value, str) else None
    if isinstance(expr, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "\0" for v in expr.values)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        a, b = _literal(expr.left), _literal(expr.right)
        return None if a is None or b is None else a + b
    return None


@pytest.mark.parametrize("lang", OTHERS)
def test_every_tooltip_written_in_the_code_is_translated(lang):
    """add_tooltip(widget, "...") anywhere, also in dialogs that no test opens."""
    missing = []
    for path in sorted([*PACKAGE.glob("*.py"), *(PACKAGE / "nodes").glob("*.py")]):
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "add_tooltip" and len(call.args) > 1:
                text = _literal(call.args[1])
                # A value in a tooltip may be one of a few words, each with its own translation.
                texts = [] if text is None else [text.replace("\0", v) for v in ("top-left", "3")]
                if texts and not any(i18n.tr_tooltip(t, lang) != t for t in texts):
                    missing.append(f"{path.name}:{call.lineno}: {text}")
    assert not missing


@pytest.mark.parametrize("lang", OTHERS)
def test_every_tooltip_of_every_inspector_is_translated(root, classes, monkeypatch, lang):
    texts = {}
    init, set_text = tooltip.Tooltip.__init__, tooltip.Tooltip.set_text
    now = [""]

    def _init(self, widget, text, *args, **kwargs):
        texts.setdefault(text, now[0])
        init(self, widget, text, *args, **kwargs)

    def _set_text(self, text):
        texts.setdefault(text, now[0])
        set_text(self, text)

    monkeypatch.setattr(tooltip.Tooltip, "__init__", _init)
    monkeypatch.setattr(tooltip.Tooltip, "set_text", _set_text)
    canvas = tk.Canvas(root)
    for k, cls in enumerate(classes):
        now[0] = cls.NODE_TYPE
        node = cls(f"insp_{k}", canvas)
        node.build_body()
        node.open_inspector()
        node.close_inspector()
        node.on_destroy()
    assert len(texts) > 1000
    assert not [f"{where}: {t}" for t, where in texts.items() if t.strip() and i18n.tr_tooltip(t, lang) == t]


# ── switching ─────────────────────────────────────────────────────────────

def test_the_choice_is_saved_and_keeps_the_other_settings(settings_file):
    i18n.set_language("zh_TW")
    assert json.loads(settings_file.read_text(encoding="utf-8")) == {
        "tooltips": True, "something": [1, 2], "language": "zh_TW"}
    assert i18n._load_language() == "zh_TW"
    settings_file.write_text('{"language": "xx"}', encoding="utf-8")
    assert i18n._load_language() == "en"
    settings_file.unlink()
    assert i18n._load_language() == "en"
    with pytest.raises(ValueError):
        i18n.set_language("xx")


def test_a_tooltip_is_translated_when_shown_and_unknown_text_stays_english(root):
    text = "Close without changing the image."
    label = tk.Label(root, text="x")
    tip = tooltip.add_tooltip(label, text)
    assert tip.shown_text()[0].replace("\n", " ") == text
    i18n.set_language("zh_TW", save=False)
    chinese, font = tip.shown_text()
    assert text not in chinese and "影像" in chinese and font[0] == i18n.font_family("Arial")
    assert tip.text == text                                    # the source stays English
    assert i18n.tr_tooltip("no such tooltip") == "no such tooltip"
    assert i18n.tr_tooltip("Name of camera 7 (shown in the plots and on the names pin).").startswith("相機 7 ")


def test_an_outdated_help_translation_is_shown_with_a_note(nodes):
    node = next(n for n in nodes if n.NODE_TYPE == "time_resample")
    text = node.get_help_text()
    good = i18n.tr_help(text, "time_resample", "zh_TW")
    old = i18n.tr_help(text + "\nA new sentence.", "time_resample", "zh_TW")
    assert old.endswith(good) and old.startswith(i18n._STALE_NOTE["zh_TW"])
    assert i18n.tr_help("Help of a private node", "no_such_node", "zh_TW") == "Help of a private node"


def test_an_open_help_window_follows_the_language(root, nodes):
    node = next(n for n in nodes if n.NODE_TYPE == "solve_pnp")
    win = node_help.show_node_help(root, node)
    root.update()
    read = lambda: win._help_text.get("1.0", "end")                      # noqa: E731
    english = read()
    assert "WHAT IT DOES" in english and "INPUT PINS" in english
    i18n.set_language("zh_TW", save=False)
    chinese = read()
    assert "設計用意" in chinese and "WHAT IT DOES" not in chinese
    schema = node.get_pin_schema()
    for pin in (*schema.inputs, *schema.outputs):                        # pin names stay English
        assert f"\n{pin.name}  (" in english and f"\n{pin.name}  (" in chinese
    assert node.DISPLAY_NAME in chinese
    assert node_help.show_node_help(root, node) is win                   # not a second window
    i18n.set_language("en", save=False)
    assert read() == english
    win.destroy()
    i18n.set_language("zh_TW", save=False)                               # a closed window is no problem


# ── the program's menus ───────────────────────────────────────────────────

def test_help_menu_and_right_click_menu(monkeypatch, settings_file, dialogs):
    from node_editor import node_editor_app as appmod
    gc.collect()
    root = tk.Tk()
    try:
        app = appmod.NodeEditorApp(root)
        menubar = root.nametowidget(root["menu"])
        assert menubar.entrycget("end", "label") == "Help"
        languages = app._language_menu
        assert [languages.entrycget(i, "label") for i in range(2)] == list(i18n.LANGUAGES.values())
        languages.invoke(1)
        assert i18n.language() == "zh_TW" and "zh_TW" in settings_file.read_text(encoding="utf-8")
        languages.invoke(0)
        assert i18n.language() == "en" and app._language_var.get() == "en"

        opened = []
        monkeypatch.setattr(appmod, "show_node_help", lambda parent, node: opened.append(node.node_id))
        app._help_menu.invoke(0)                                         # nothing is selected yet
        assert not opened and dialogs[-1][0] == "showinfo"

        shown = []
        monkeypatch.setattr(tk.Menu, "tk_popup", lambda self, *a, **k: shown.append(self))
        cls = next(c for es in discover_nodes(str(PACKAGE / "nodes")).values() for _n, c in es
                   if c.NODE_TYPE == "scalar_input")
        node_id = app._spawn_node(cls).node_id
        monkeypatch.setattr(app, "_item_at", lambda *_a: 1)
        monkeypatch.setattr(app, "_node_id_from_tags", lambda _tags: node_id)
        event = type("E", (), {"x": 0, "y": 0, "x_root": 0, "y_root": 0})()
        app._on_canvas_right_click(event)
        menu = shown[-1]
        entry = next(i for i in range(menu.index("end") + 1)
                     if menu.type(i) == "command" and menu.entrycget(i, "label") == "Help...")
        menu.invoke(entry)
        assert opened == [node_id]
    finally:
        root.destroy()
