import gc
import re
import time
import tkinter as tk

from node_editor import node_editor_app as appmod
from node_editor.node_editor_app import NodeEditorApp
from node_editor.nodes.array_nodes import ArrayViewerNode
from node_editor.nodes.scalar_nodes import ScalarInputNode


def _wait(root, app):
    t = time.time()
    while app._project_progress_start is not None:
        root.update()
        time.sleep(0.01)
        assert time.time() - t < 60
    return app._project_progress_text.get("1.0", "end")


def test_load_and_save_list_every_node_and_steps_that_add_up(tmp_path, monkeypatch):
    gc.collect()
    root = tk.Tk()
    root.withdraw()
    try:
        app = NodeEditorApp(root)
        for cls in (ScalarInputNode, ArrayViewerNode):
            app._node_type_map[cls.NODE_TYPE] = cls
        a = app._spawn_node(ScalarInputNode, x=50, y=50)
        b = app._spawn_node(ArrayViewerNode, x=350, y=50)
        app._set_project_path(str(tmp_path / "p.xlsx"))

        assert app._file_save() is True
        save_text = _wait(root, app)
        assert "  settings  " in save_text and a.node_id in save_text and b.node_id in save_text
        assert "writing the project file:" in save_text and "Summary (save took" in save_text

        monkeypatch.setattr(appmod.filedialog, "askopenfilename", lambda **_k: str(tmp_path / "p.xlsx"))
        app._file_load_last_finished_at = None
        app._file_load()
        text = _wait(root, app)
        for step in ("reading the project file:", "removing the nodes of the previous project:",
                     "nodes + restoring their settings:", "restoring 0 links:", "Summary (load took"):
            assert step in text, step
        assert text.count("  restored  ") == 2 and "  computed  " in text
        # the steps in the summary add up to the total
        summary = text[text.index("Summary (load took"):]
        total = float(re.search(r"Summary \(load took ([0-9.]+) s\)", summary).group(1))
        steps = [float(x) for x in re.findall(r"^  [^(\d].*?\s([0-9]+\.[0-9]{3}) s\s+[0-9.]+ %$", summary, re.M)]
        assert steps and abs(sum(steps) - total) < 0.01 + 0.002 * len(steps)
        for n in list(app.canvas_nodes.values()):
            n.on_destroy()
    finally:
        root.destroy()
