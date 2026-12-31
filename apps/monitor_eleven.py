"""
The "ElevenLabs" page of the desktop monitor: this month's characters against the
limit, the voices the server may use, and the latest requests they spoke in.
From ``GET /debug/elevenlabs``; the numbers are the server's own count.
"""
from __future__ import annotations

import calendar
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from apps.monitor_audio import _Tab
from apps.monitor_live import ELEVEN, eleven_budget, fit, purpose, rrect
from apps.monitor_ui import StatTile

STATES = {"done": "done", "error": "failed", "rejected": "server busy", "cancelled": "stopped"}


def size(n: float) -> str:
    return f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{n / 1024:.0f} KB"


def month_name(month: str) -> str:
    """"2026-12" -> "December 2026"."""
    y, m = month.split("-")
    return f"{calendar.month_name[int(m)]} {y}"


def request_row(r: dict, world_name=lambda wid: None) -> tuple:
    """(time, what for, voices, lines, characters, result) of one request."""
    e, what = r["eleven"], purpose(r, world_name)
    # refused before anything was sent, or every line was on disk already
    chars = f"{e['chars']:,}" if e.get("chars") else "0, saved" if r["state"] == "done" else "0"
    return (time.strftime("%H:%M:%S", time.localtime(r["t_end"])), " · ".join(x for x in what[:2] if x)
            or " ".join(r["text"].split()), ", ".join(e["voices"]), str(e["lines"]), chars,
            r.get("error") or STATES.get(r["state"], r["state"]))


class ElevenTab(_Tab):
    def __init__(self, parent, colors, world_name):
        super().__init__(parent, colors)
        self.world_name, self.data, self._rows = world_name, None, None
        self.f, self.f_title = tkfont.Font(family="Segoe UI", size=9), tkfont.Font(family="Segoe UI Semibold", size=10)
        self.l_none = ttk.Label(self, text="", foreground=colors["muted"], justify="center", font=("Segoe UI", 11))
        self.box = ttk.Frame(self)
        self.budget = tk.Canvas(self.box, height=96, bg=colors["panel"], highlightthickness=0)
        self.budget.pack(fill="x")
        self.budget.bind("<Configure>", lambda _e: self._draw_budget())
        tiles = ttk.Frame(self.box)
        tiles.pack(fill="x", pady=(10, 0))
        self.tiles = {}
        for i, (key, title) in enumerate((("left", "Characters left"), ("today", "Requests since the server started"),
                                          ("saved", "Lines kept on disk"), ("model", "Model"))):
            tiles.columnconfigure(i, weight=1, uniform="t")
            t = self.tiles[key] = StatTile(tiles, title, ELEVEN)
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 5, 0 if i == 3 else 5))
        self.requests = self._table("LATEST REQUESTS", ("text", "voices", "lines", "chars", "result"), [
            ("Time", 90, "w"), ("For", 300, "w"), ("Voices", 210, "w"), ("Lines", 60, "e"), ("Characters", 90, "e"),
            ("Result", 260, "w")], 3, True)
        self.requests.column("#0", stretch=False)
        self.requests.column("result", stretch=True)
        self.l_more = ttk.Label(self.box, text="", foreground=colors["muted"], font=("Segoe UI", 9))
        self.l_more.pack(fill="x", pady=(6, 0))
        self.l_more.bind("<Configure>", lambda e: self.l_more.configure(wraplength=max(200, e.width - 4)))
        self.requests.bind("<<TreeviewSelect>>", lambda _e: self._more())
        self.voices = self._table("VOICES", ("gender", "text"), [("Name", 210, "w"), ("Gender", 90, "w"),
                                                                 ("Description", 500, "w")], 4, False)
        self.voices.column("#0", stretch=False)
        self.requests.tag_configure("bad", foreground=colors["bad"])

    def _table(self, title, columns, widths, height, grow):
        ttk.Label(self.box, text=title, foreground=self.C["muted"], font=("Segoe UI", 8)).pack(anchor="w", pady=(12, 4))
        frame = ttk.Frame(self.box)
        frame.pack(fill="both", expand=grow)
        tree, bar = self._tree(frame, columns, widths, height)
        bar.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        return tree

    def show(self, d: dict | None, err: str | None) -> None:
        self.data = d
        if not d or not d.get("on"):
            self.box.pack_forget()
            self.l_none.configure(text={"404": "This server cannot report on ElevenLabs yet: restart it (Restart server).",
                                        "401": "The server wants an API key: set VIENEU_API_KEY in .env or pass --api-key."}
                                  .get(err, f"Server unreachable ({err}).") if d is None else
                                  "ElevenLabs voices are off on this server.\n"
                                  "docs/elevenlabs.vi.md says what to set; the server's log says what is missing.")
            self.l_none.pack(expand=True)
            return
        self.l_none.pack_forget()
        self.box.pack(fill="both", expand=True)
        year, month = map(int, d["month"].split("-"))
        days = calendar.monthrange(year, month)[1] - time.localtime().tm_mday + 1
        left = max(0, d["limit"] - d["characters"])
        level = eleven_budget(d)[0]
        self.tiles["left"].set("—" if d["error"] else f"{left:,}", f"new count in {days} day{'' if days == 1 else 's'}",
                               level=level if level != "ok" else "fg")
        failed = sum(r["state"] != "done" for r in d["requests"])
        n = len(d["requests"])
        self.tiles["today"].set(f"{n}+" if n >= 40 else str(n), f"{failed} did not finish" if failed else "all finished"
                                if n else "none yet")
        self.tiles["saved"].set(f"{d['saved_lines']:,}", f"{size(d['saved_bytes'])} · reading them again is free")
        self.tiles["model"].set(d["model"], f"{len(d['voices'])} voices")
        self._draw_budget()
        rows = ([(v["name"], v["gender"], v["description"]) for v in d["voices"]],
                [request_row(r, self.world_name) for r in d["requests"]])
        if rows == self._rows:                   # keep the scroll position and selection
            return
        self._rows = rows
        for tree, data in zip((self.voices, self.requests), rows):
            tree.delete(*tree.get_children())
            for name, *values in data:
                tree.insert("", "end", text=name, values=values)
        for item, r in zip(self.requests.get_children(), d["requests"]):
            self.requests.item(item, tags=("bad",) if r["state"] in ("error", "rejected") else ())
        self._more()

    def _more(self):
        """The picked request in full: the columns cut long texts and reasons."""
        picked = self.requests.selection()
        row = self._rows[1][self.requests.index(picked[0])] if picked and self._rows else None
        self.l_more.configure(text="Select a request to read it in full." if row is None
                              else f"{row[1]}  ·  {row[2]}  ·  {row[5]}")

    def _draw_budget(self):
        c, C, d = self.budget, self.C, self.data
        c.delete("all")
        W = c.winfo_width()
        if not d or not d.get("on") or W < 200:
            return
        level, text = eleven_budget(d)
        share = min(1.0, d["characters"] / d["limit"]) if d["limit"] else 1.0
        title = f"{month_name(d['month'])}   {text}"
        c.create_text(14, 20, anchor="w", text=title, fill=C["fg"], font=self.f_title)
        if not d["error"]:
            c.create_text(W - 14, 20, anchor="e", text=f"{share * 100:.1f}% used", fill=C["muted"], font=self.f)
        rrect(c, 14, 38, W - 14, 50, 6, fill=C["line"], outline="")
        if d["characters"]:
            rrect(c, 14, 38, 14 + max(12, (W - 28) * share), 50, 6, fill=ELEVEN if level == "ok" else C[level], outline="")
        before = [f"{month_name(m)}: {n:,}" for m, n in sorted(d["months"].items(), reverse=True) if m != d["month"]][:4]
        note = d["error"] or ("Earlier: " + "  ·  ".join(before) if before else
                              "Counted by this server: what it sent to ElevenLabs, tags included. "
                              "Use outside this server is not in it.")
        c.create_text(14, 74, anchor="w", text=fit(self.f, note, W - 28), fill=C["bad" if d["error"] else "muted"],
                      font=self.f)
