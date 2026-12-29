"""Trigger convention (node_editor/CONVENTIONS.md, "Triggers"): a trigger
value is an EVENT NUMBER; sources count 1, 2, 3 ...; consumers react once
per new value (BaseNode.triggered). Old 1 -> 0 pulses still work."""

import gc
import tkinter as tk

import pytest

from node_editor.nodes.scalar_nodes import ScalarAccumulatorNode as CounterNode
from node_editor.nodes.loop_nodes import BatchRunnerNode
from node_editor.nodes.scalar_nodes import ScalarAccumulatorNode
from node_editor.nodes.trigger import TriggerNode


@pytest.fixture(scope="module")
def canvas():
    gc.collect()
    root = tk.Tk()
    root.withdraw()
    yield tk.Canvas(root)
    root.destroy()


def test_triggered_fires_once_per_new_event_number_and_on_old_pulses(canvas):
    n = CounterNode("c", canvas)
    seq = [None, 0, 1, 1, 2, 2, 3]                       # event numbers, repeated by recomputes
    assert [n.triggered({"t": v}, "t") for v in seq] == [False, False, True, False, True, False, True]
    n2 = CounterNode("c2", canvas)
    pulses = [0.0, 1.0, 0.0, 1.0, 0.0]                   # an old-style pulse source
    assert [n2.triggered({"t": v}, "t") for v in pulses] == [False, True, False, True, False]
    assert n2.triggered({}, "other") is False             # unlinked pin
    assert n2.trigger_is_on("off") is False and n2.trigger_is_on("1") is True
    assert [n2.next_trigger("x") for _ in range(3)] == [1.0, 2.0, 3.0] and n2.last_trigger("x") == 3.0


def test_counter_and_accumulator_count_events_not_recomputes(canvas):
    c = CounterNode("c", canvas)
    for v in (1.0, 1.0, 1.0, 2.0, 2.0):                  # a recompute repeats the last event number
        out = c.compute({"trigger": v})
    assert out["count"] == 2.0
    a = ScalarAccumulatorNode("a", canvas)
    for v in (1.0, 1.0, 2.0):
        out = a.compute({"value": 5.0, "trigger": v})
    assert out["count"] == 2.0 and out["sum"] == 10.0


def test_sources_send_growing_event_numbers(canvas):
    t = TriggerNode("t", canvas)
    t.build_body()
    sent = []
    t._on_output_ready = lambda _nid, out: sent.append(out["trigger"])
    t._emit_trigger("button")
    t._emit_trigger("button")
    assert sent == [1.0, 2.0]                                # one push per event, no 0 in between
    assert t.compute({})["trigger"] == 2.0                    # a recompute repeats the number: no new event
    assert t.compute({"trig": 1.0}) and sent == [1.0, 2.0, 3.0]   # an input event fires once
    t.compute({"trig": 1.0})
    assert sent == [1.0, 2.0, 3.0]

    b = BatchRunnerNode("b", canvas)
    b.build_body()
    steps = []
    b._on_output_ready = lambda _nid, out: steps.append((out["trigger"], out["done"]))
    b._running, b._iter_values, b._iter_pos = True, [1, 2, 3], 0
    for _ in range(4):
        b._tick_loop()
    b._stop_loop("done")
    assert [s[0] for s in steps[:3]] == [1.0, 2.0, 3.0]     # every step is a new event (was a fixed 1.0)
    assert steps[-1] == (3.0, 1.0)                           # 'done' fires once at the end
