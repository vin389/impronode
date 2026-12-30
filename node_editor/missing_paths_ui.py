# node_editor/missing_paths_ui.py
"""
File > Find Missing Files...: lists the file paths of ALL nodes that do not
exist (e.g. the photos were moved to another drive) and replaces a folder in
thousands of them at once, after a check. The work is done by
project_paths.py; the app supplies the graph and takes it back:

    app.graph_snapshot()                  -> (nodes, links, data)
    app.replace_graph(nodes, links, data)    the same graph with new paths
"""

from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from node_editor import project_paths as pp
from node_editor.project_context import get_project_directory
from node_editor.tooltip import add_tooltip

VIEW_MISSING, VIEW_ABSOLUTE, VIEW_ALL = "missing paths", "paths on another drive", "all paths"
_MAX_CHILDREN = 5000


class MissingPathsDialog:
    def __init__(self, app):
        self.app = app
        self.refs: list[pp.PathRef] = []
        self.plan: list[pp.Change] | None = None           # of the last Check, for the current entries
        self._undo = None
        self._groups: dict[str, list[pp.PathRef]] = {}
        self._new_of: dict[int, pp.Change] = {}

        win = self.window = tk.Toplevel(app.root)
        win.title("Find Missing Files")
        win.geometry("1200x640")
        win.minsize(720, 420)
        win.transient(app.root)
        self.old_var, self.new_var = tk.StringVar(), tk.StringVar()
        self.view_var = tk.StringVar(value=VIEW_MISSING)
        self.info_var, self.result_var = tk.StringVar(), tk.StringVar()
        self._build()
        for v in (self.old_var, self.new_var):
            v.trace_add("write", lambda *_a: self._forget_check())
        self.rescan()
        if app.root.winfo_viewable():
            # Modal: the graph must not change between Check, Replace and Undo.
            win.wait_visibility()
            win.grab_set()

    # ── widgets ───────────────────────────────────────────────────────────
    def _build(self) -> None:
        win = self.window
        top = tk.Frame(win)
        top.pack(side="top", fill="x", padx=10, pady=(10, 4))
        tk.Label(top, text="Show:").pack(side="left")
        view = ttk.Combobox(top, textvariable=self.view_var, values=(VIEW_MISSING, VIEW_ABSOLUTE, VIEW_ALL),
                            state="readonly", width=24)
        view.pack(side="left", padx=(4, 12))
        view.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
        add_tooltip(view, "Which paths are listed. Replacing changes only listed paths.\n"
                          "missing paths: the file or folder does not exist.\n"
                          "paths on another drive: they cannot be stored relative to the project file, so they "
                          "break when the data is moved.\n"
                          "all paths: every path held by a node.", name="missing_files__view")
        rescan = tk.Button(top, text="Search again", command=self.rescan)
        rescan.pack(side="left")
        add_tooltip(rescan, "Reads the paths of all nodes and looks for the files again, e.g. after you copied "
                            "files or connected a drive.", name="missing_files__search_again")
        tk.Label(top, textvariable=self.info_var, anchor="w").pack(side="left", padx=12, fill="x", expand=True)

        # Bottom rows first: they keep their space when the window is small.
        bottom = tk.Frame(win)
        bottom.pack(side="bottom", fill="x", padx=10, pady=(4, 10))
        form = tk.Frame(win)
        form.pack(side="bottom", fill="x", padx=10, pady=4)
        form.grid_columnconfigure(1, weight=1)
        tk.Label(form, text="Replace folder:").grid(row=0, column=0, sticky="w", pady=2)
        old = tk.Entry(form, textvariable=self.old_var)
        old.grid(row=0, column=1, sticky="ew", padx=6)
        add_tooltip(old, "The beginning of the paths to replace, e.g. h:\\aa\\bb\\cc\\my_pics\\ . Every listed path "
                         "in this folder or its sub-folders is changed. Click a folder in the list to fill this in; "
                         "you may shorten it to replace several folders at once. Upper / lower case does not matter.",
                    name="missing_files__replace_folder")
        suggest = tk.Button(form, text="Suggest", width=10, command=self.suggest)
        suggest.grid(row=0, column=2, sticky="ew")
        add_tooltip(suggest, "Looks for the selected folder (or the first one) near the project file: the same "
                             "sub-folders in the project's folder or a folder above it. Fills in both fields; "
                             "nothing is changed yet.", name="missing_files__suggest")
        tk.Label(form, text="with folder:").grid(row=1, column=0, sticky="w", pady=2)
        new = tk.Entry(form, textvariable=self.new_var)
        new.grid(row=1, column=1, sticky="ew", padx=6)
        add_tooltip(new, "The folder that takes its place, e.g. d:\\my_data\\my_pics\\ . The rest of each path stays "
                         "the same. A relative folder is taken from the folder of the project file.",
                    name="missing_files__with_folder")
        browse = tk.Button(form, text="Browse...", width=10, command=self._browse)
        browse.grid(row=1, column=2, sticky="ew")
        add_tooltip(browse, "Choose the folder that takes its place.", name="missing_files__browse")
        tk.Label(form, textvariable=self.result_var, anchor="w", justify="left", fg="#1f4e79").grid(
            row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))

        close = tk.Button(bottom, text="Close", width=12, command=win.destroy)
        close.pack(side="right")
        add_tooltip(close, "Closes this window. Replaced paths are in the open project; save the project to keep "
                           "them.", name="missing_files__close")
        self.undo_btn = tk.Button(bottom, text="Undo replace", width=12, state="disabled", command=self.undo)
        self.undo_btn.pack(side="right", padx=6)
        add_tooltip(self.undo_btn, "Puts the paths back as they were before the last replacement made in this "
                                   "window.", name="missing_files__undo")
        check = tk.Button(bottom, text="Check", width=12, command=self.check)
        check.pack(side="left")
        add_tooltip(check, "Shows what the replacement would give, without changing anything: the new paths are "
                           "listed in the last column, with how many of them exist.", name="missing_files__check")
        self.replace_btn = tk.Button(bottom, text="Replace", width=12, command=self.replace)
        self.replace_btn.pack(side="left", padx=6)
        add_tooltip(self.replace_btn, "Checks first, then changes the listed paths in all nodes. If some new paths "
                                      "do not exist, you are asked what to do. The nodes are then set up again, as "
                                      "when the project is opened: results not stored in the project are computed "
                                      "again. The project file changes only when you save.",
                    name="missing_files__replace")

        mid = tk.Frame(win)
        mid.pack(side="top", fill="both", expand=True, padx=10, pady=4)
        tree = self.tree = ttk.Treeview(mid, columns=("n", "nodes", "new"), selectmode="browse")
        for col, text, width, stretch in (("#0", "Folder / file", 540, True), ("n", "Paths", 60, False),
                                          ("nodes", "Used by (node: setting)", 220, True),
                                          ("new", "After replacing", 340, True)):
            tree.heading(col, text=text, anchor="w")
            tree.column(col, width=width, stretch=stretch, anchor="w")
        bar = ttk.Scrollbar(mid, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        tree.tag_configure("ok", foreground="#1b7a2f")
        tree.tag_configure("bad", foreground="#b3261e")
        tree.bind("<<TreeviewOpen>>", self._on_open)
        tree.bind("<<TreeviewSelect>>", self._on_select)
        add_tooltip(tree, "The paths, one row per folder. Open a row (+) to see its files. Click a folder to put it "
                          "into 'Replace folder'. Red: does not exist; green: exists.", name="missing_files__list")

    # ── list ──────────────────────────────────────────────────────────────
    def rescan(self) -> None:
        nodes, _links, data = self.app.graph_snapshot()
        base = self._base()
        self.window.configure(cursor="watch")
        try:
            self.refs = pp.collect(nodes, data, base)
            pp.check(self.refs)
        finally:
            self.window.configure(cursor="")
        self.refresh()

    @staticmethod
    def _base() -> str | None:
        d = get_project_directory()
        return str(d) if d else None

    def shown(self) -> list[pp.PathRef]:
        """The paths of the current view (= those a replacement may change)."""
        view = self.view_var.get()
        if view == VIEW_MISSING:
            return pp.missing(self.refs)
        if view == VIEW_ABSOLUTE:
            base = self._base()
            return [r for r in self.refs if base is None or pp.to_relative(r.path, base) is None]
        return self.refs

    def refresh(self) -> None:
        shown = self.shown()
        self.plan, self._new_of = None, {}
        self.result_var.set("")
        self._fill(shown)
        n = len({os.path.normcase(r.path) for r in shown})
        total = len({os.path.normcase(r.path) for r in self.refs})
        text = f"{n} of {total} files / folders listed ({len(shown)} places in the nodes)"
        self.info_var.set("All files and folders of the nodes were found."
                          if not shown and self.view_var.get() == VIEW_MISSING else text)

    def _fill(self, shown) -> None:
        tree = self.tree
        tree.delete(*tree.get_children())
        self._groups = {}
        for r in shown:
            self._groups.setdefault(os.path.dirname(r.path), []).append(r)
        for k, folder in enumerate(sorted(self._groups, key=str.lower)):
            refs = self._groups[folder]
            uses = sorted({f"{r.node_name}: {r.where}" for r in refs})
            iid = tree.insert("", "end", iid=f"g{k}", text=folder, tags=self._tag(refs),
                              values=(len(refs), "; ".join(uses[:3]) + (" ..." if len(uses) > 3 else ""),
                                      self._new_text(refs)))
            tree.insert(iid, "end", text="...")             # filled when opened

    def _tag(self, refs) -> tuple:
        done = [self._new_of[id(r)].exists if id(r) in self._new_of else r.exists for r in refs]
        return ("ok",) if all(done) else ("bad",)

    def _new_text(self, refs) -> str:
        new = [self._new_of[id(r)] for r in refs if id(r) in self._new_of]
        if not new:
            return ""
        return f"{sum(c.exists for c in new)} of {len(new)} exist: {os.path.dirname(new[0].new_path)}"

    def _on_open(self, _event=None) -> None:
        iid = self.tree.focus()
        kids = self.tree.get_children(iid)
        if not iid.startswith("g") or len(kids) != 1 or self.tree.item(kids[0], "text") != "...":
            return
        self.tree.delete(*kids)
        refs = self._groups[self.tree.item(iid, "text")]
        for r in refs[:_MAX_CHILDREN]:
            c = self._new_of.get(id(r))
            new = "" if c is None else ("exists: " if c.exists else "NOT FOUND: ") + c.new_path
            self.tree.insert(iid, "end", text=os.path.basename(r.path), tags=self._tag([r]),
                             values=("", f"{r.node_name}: {r.where}", new))
        if len(refs) > _MAX_CHILDREN:
            self.tree.insert(iid, "end", text=f"... and {len(refs) - _MAX_CHILDREN} more")

    def _on_select(self, _event=None) -> None:
        folder = self._selected_folder()
        if folder and not self.tree.parent(self.tree.focus()):
            self.old_var.set(folder)

    def _selected_folder(self) -> str | None:
        iid = self.tree.focus()
        iid = self.tree.parent(iid) or iid
        return self.tree.item(iid, "text") if iid else None

    # ── replacing ─────────────────────────────────────────────────────────
    def _forget_check(self) -> None:
        if self.plan is not None:
            self.plan, self._new_of = None, {}
            self._fill(self.shown())
        self.result_var.set("")

    def _browse(self) -> None:
        d = filedialog.askdirectory(parent=self.window, title="Folder that takes its place",
                                    initialdir=self.new_var.get() or self._base() or None)
        if d:
            self.new_var.set(os.path.normpath(d))

    def suggest(self) -> None:
        base, shown = self._base(), self.shown()
        folder = self._selected_folder()
        refs = self._groups.get(folder) if folder else None
        found = None
        if base:
            seen = set()
            for r in (refs or shown):
                # The path itself; for a file (it may be deleted) also its folder.
                is_file = bool(os.path.splitext(r.path)[1])
                for p in (r.path, os.path.dirname(r.path))[:2 if is_file else 1]:
                    if p not in seen and len(seen) < 200:
                        seen.add(p)
                        found = found or pp.suggest(p, base)
                if found:
                    break
        if not found:
            self.result_var.set("No matching folder was found near the project file. Use Browse... to choose it.")
            return
        self.old_var.set(found[0])
        self.new_var.set(found[1])
        self.check()

    def check(self) -> bool:
        """Preview; False if the entries cannot be used."""
        base = self._base()
        old, new = pp.clean_folder(self.old_var.get(), base), pp.clean_folder(self.new_var.get(), base)
        if not old or not new:
            self.result_var.set("Fill in both folders first.")
            return False
        if not (pp.is_absolute(old) and pp.is_absolute(new)):
            self.result_var.set("Give full folder names, e.g. d:\\my_data\\my_pics .")
            return False
        self.plan = pp.plan_replace(self.shown(), old, new)
        self._new_of = {id(c.ref): c for c in self.plan}
        self._fill(self.shown())
        if not self.plan:
            self.result_var.set(f"No listed path is in {old} . Nothing would change.")
            return False
        found = sum(c.exists for c in self.plan)
        text = f"{len(self.plan)} path(s) would change: {found} of the new paths exist, " \
               f"{len(self.plan) - found} do not."
        if not os.path.isdir(new):
            text += f"  The folder {new} does not exist."
        elif base and pp.to_relative(new, base) is None:
            text += "  They stay absolute: the folder is on another drive than the project file."
        self.result_var.set(text)
        return True

    def replace(self) -> None:
        if not self.check():
            return
        plan = self.plan
        bad = [c for c in plan if not c.exists]
        if bad:
            sample = "\n".join(c.new_path for c in bad[:5]) + ("\n..." if len(bad) > 5 else "")
            answer = messagebox.askyesnocancel(
                "Some New Paths Do Not Exist",
                f"{len(bad)} of the {len(plan)} new paths do not exist, e.g.\n\n{sample}\n\n"
                "Yes: replace all\nNo: replace only those that exist\nCancel: change nothing",
                parent=self.window)
            if answer is None:
                return
            if not answer:
                plan = [c for c in plan if c.exists]
        elif not messagebox.askokcancel(
                "Replace Paths", f"Replace {len(plan)} path(s)? All new paths exist.\n\nThe project file changes "
                "only when you save the project.", parent=self.window):
            return
        if not plan:
            self.result_var.set("Nothing was changed.")
            return
        before = self.app.graph_snapshot()
        nodes, links, data = before
        try:
            new_nodes, new_data = pp.apply_plan(nodes, data, plan, self._base())
            self.app.replace_graph(new_nodes, links, new_data)
        except Exception as e:                             # noqa: BLE001 -- the graph must come back
            self.app.replace_graph(*before)
            messagebox.showerror("Replace Failed", f"{e}\n\nThe paths were left as they were.", parent=self.window)
            self.rescan()
            return
        self._undo = before
        self.undo_btn.configure(state="normal")
        self.rescan()
        self.result_var.set(f"{len(plan)} path(s) were replaced. Save the project to keep them.")

    def undo(self) -> None:
        if self._undo is None:
            return
        before, self._undo = self._undo, None
        self.undo_btn.configure(state="disabled")
        self.app.replace_graph(*before)
        self.rescan()
        self.result_var.set("The last replacement was undone.")
