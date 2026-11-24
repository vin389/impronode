import gc
import tkinter as tk

from node_editor.node_editor_app import NodeEditorApp
from node_editor.nodes.scalar_nodes import ScalarInputNode


def _drag(canvas, button, path):
    canvas.event_generate(f"<ButtonPress-{button}>", x=path[0][0], y=path[0][1])
    for x, y in path[1:]:
        canvas.event_generate(f"<B{button}-Motion>", x=x, y=y)
    canvas.event_generate(f"<ButtonRelease-{button}>", x=path[-1][0], y=path[-1][1])
    canvas.update()


def _view(canvas):
    return canvas.canvasx(0), canvas.canvasy(0)


def test_left_drag_pans_empty_canvas_and_keeps_other_left_button_actions(monkeypatch):
    gc.collect()
    root = tk.Tk()
    root.geometry("900x600+50+50")
    try:
        app = NodeEditorApp(root)
        root.update()
        c = app.canvas
        node = app._spawn_node(ScalarInputNode, x=300, y=200)
        app._select_node(node.node_id)
        root.update()

        # Left drag on empty canvas: the view moves, the selection stays.
        c.xview_moveto(0.2)
        c.yview_moveto(0.2)
        root.update()
        before = _view(c)
        _drag(c, 1, [(40, 40), (60, 50), (120, 90), (140, 110)])
        after = _view(c)
        assert after != before and after[0] < before[0] and after[1] < before[1]   # content follows the mouse
        assert app._selected_node_ids == {node.node_id}
        assert str(c.cget("cursor")) == ""

        # A plain left click on empty canvas clears the selection (as before).
        ex, ey = next((x, y) for x in range(20, 800, 40) for y in range(20, 500, 40)
                      if app._item_at(c.canvasx(x), c.canvasy(y)) is None)
        _drag(c, 1, [(ex, ey)])
        assert app._selected_node_ids == set()

        # Left drag on a node still moves the node, not the view.
        view = _view(c)
        nx, ny = node.x, node.y
        sx, sy = int(nx - view[0] + 30), int(ny - view[1] + 10)
        _drag(c, 1, [(sx, sy), (sx + 20, sy + 10), (sx + 60, sy + 40)])
        assert (node.x, node.y) != (nx, ny) and _view(c) == view

        # Right drag still pans; a right click (no drag) still opens the menu.
        calls = []
        monkeypatch.setattr(app, "_on_canvas_right_click", lambda e: calls.append(e))
        view = _view(c)
        _drag(c, 3, [(40, 300), (90, 330)])
        assert _view(c) != view and calls == []
        _drag(c, 3, [(40, 300)])
        assert len(calls) == 1
        node.on_destroy()
    finally:
        root.destroy()
