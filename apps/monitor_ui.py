"""
Look and small widgets of the desktop monitor: colours, the ttk style, the
sidebar, stat tiles with a sparkline and time charts with a hover read-out.
Plain Tk canvases, no extra packages.
"""
from __future__ import annotations

import ctypes
import math
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from apps.monitor_live import fit, mix

# cpu / gpu / accent double as chart series colours: told apart on `panel` with colour-blind vision too
COLORS = {"bg": "#0f1319", "panel": "#171b22", "raised": "#222935", "line": "#2a323e", "field": "#0b0e13",
          "fg": "#e6e8eb", "muted": "#929baa",
          "ok": "#3fb950", "warn": "#d29922", "bad": "#f85149",
          "accent": "#3987e5", "cpu": "#199e70", "gpu": "#d95926"}
ICON_FONT = "Segoe MDL2 Assets"          # ships with Windows 10 and 11


# ── data helpers ──────────────────────────────────────────────────────────────
def median(values) -> float | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def bucket_max(points, t0: float, t1: float, n: int) -> list:
    """``[(t, v)]`` in t0..t1 reduced to at most ``n`` points, each the highest of its slice, so a
    short peak survives. A slice holding only ``None`` stays ``None`` (a gap in the line)."""
    points = [p for p in points if t0 <= p[0] <= t1]
    if len(points) <= n:
        return points
    out, width, last = [], (t1 - t0) / n, None
    for t, v in points:
        k = int((t - t0) / width)
        if k != last:
            out.append((t, v))
            last = k
        elif v is not None and (out[-1][1] is None or v > out[-1][1]):
            out[-1] = (t, v)
    return out


def nice_max(v: float) -> float:
    """The next 1 / 2 / 4 / 5 × 10ⁿ from ``v`` up (its half is a round number too)."""
    if v <= 0:
        return 1.0
    base = 10 ** math.floor(math.log10(v))
    return next(m * base for m in (1, 2, 4, 5, 10) if m * base >= v)


def overall(st: dict) -> tuple[str, str]:
    """(level, sentence) for the whole service from the poll results."""
    if not st:
        return "muted", "Checking…"
    if not st.get("local"):
        return "bad", "The speech server is down"
    if st["local"].get("status") != "ok":
        return "bad", "The speech server reports a problem"
    if not st.get("tunnel_proc"):
        return "bad", "The Cloudflare tunnel is stopped"
    if not st.get("public"):
        return "bad", "The public URL is unreachable"
    if st.get("task") != "Running":
        return "warn", "Serving, but the auto-start task is not running"
    if st["local"].get("waiting"):
        return "warn", f"Busy: {st['local']['waiting']} waiting for a stream"
    return "ok", "Everything is running"


# ── window and style ──────────────────────────────────────────────────────────
def dress_window(root: tk.Tk) -> None:
    """Dark title bar (Windows 10 2004+) and the app's own icon."""
    img = tk.PhotoImage(width=32, height=32)
    for i, h in enumerate((8, 18, 28, 14, 22, 10)):
        x = 2 + i * 5
        img.put(COLORS["accent"], to=(x, 16 - h // 2, x + 3, 16 + h // 2))
    root.iconphoto(True, img)
    try:
        root.update_idletasks()
        user32 = ctypes.windll.user32
        user32.GetParent.restype = ctypes.c_void_p
        hwnd = ctypes.c_void_p(user32.GetParent(ctypes.c_void_p(root.winfo_id())))
        on = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), 4)   # USE_IMMERSIVE_DARK_MODE
    except Exception:
        pass


def apply_style(root: tk.Tk) -> ttk.Style:
    s, c = ttk.Style(root), COLORS
    s.theme_use("clam")
    # clam draws light bevels unless every border colour is set
    s.configure(".", background=c["bg"], foreground=c["fg"], fieldbackground=c["field"], font=("Segoe UI", 10),
                bordercolor=c["line"], lightcolor=c["line"], darkcolor=c["line"], troughcolor=c["bg"],
                focuscolor=c["accent"], insertcolor=c["fg"], selectbackground="#264f78", selectforeground="#ffffff")
    s.configure("Card.TFrame", background=c["panel"])
    for name, extra in (("TButton", {}), ("Danger.TButton", {"foreground": "#ff8a80"})):
        s.configure(name, **{"background": c["raised"], "foreground": c["fg"], "borderwidth": 0, "relief": "flat",
                             "padding": (12, 6), **extra})
        s.map(name, background=[("disabled", c["panel"]), ("active", c["line"])],
              foreground=[("disabled", "#5b6473")])
    s.configure("TEntry", borderwidth=1, padding=5)
    s.map("TEntry", bordercolor=[("focus", c["accent"])], lightcolor=[("focus", c["accent"])],
          fieldbackground=[("readonly", c["panel"])])
    for w in ("TCheckbutton", "TRadiobutton"):
        s.configure(w, background=c["bg"], foreground=c["fg"], indicatorbackground=c["field"],
                    indicatorforeground=c["accent"], upperbordercolor=c["muted"], lowerbordercolor=c["muted"])
        s.map(w, background=[("active", c["bg"])], indicatorbackground=[("active", c["raised"])])
    # scrollbars: a slim thumb, no arrows
    for o, sticky in (("Vertical", "ns"), ("Horizontal", "we")):
        s.layout(f"{o}.TScrollbar", [(f"{o}.Scrollbar.trough", {"sticky": sticky, "children": [
            (f"{o}.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        s.configure(f"{o}.TScrollbar", background=c["line"], troughcolor=c["field"], bordercolor=c["field"],
                    lightcolor=c["line"], darkcolor=c["line"], gripcount=0, arrowsize=10, width=10)
        s.map(f"{o}.TScrollbar", background=[("disabled", c["field"]), ("active", c["muted"])],
              lightcolor=[("disabled", c["field"])], darkcolor=[("disabled", c["field"])])
    s.configure("Sash", background=c["bg"], bordercolor=c["bg"], lightcolor=c["bg"], darkcolor=c["bg"], gripcount=0)
    return s


# ── widgets ───────────────────────────────────────────────────────────────────
class Segmented(tk.Frame):
    """A row of choices, one picked. ``set_badge`` adds a count after a choice's name."""

    def __init__(self, parent, choices, command, value=None):
        super().__init__(parent, bg=COLORS["panel"], padx=2, pady=2)
        self.command, self.value, self.labels, self.names = command, value or choices[0], {}, {}
        for name in choices:
            b = tk.Label(self, text=name, font=("Segoe UI", 9), padx=12, pady=4, cursor="hand2")
            b.pack(side="left")
            b.bind("<Button-1>", lambda _e, n=name: self.pick(n))
            self.labels[name], self.names[name] = b, name
        self._paint()

    def pick(self, name):
        self.value = name
        self._paint()
        self.command(name)

    def set_badge(self, name, n: int):
        text = f"{name}  {n}" if n else name
        if self.names[name] != text:
            self.names[name] = text
            self.labels[name].configure(text=text)

    def _paint(self):
        for name, b in self.labels.items():
            on = name == self.value
            b.configure(bg=COLORS["raised"] if on else COLORS["panel"], fg=COLORS["fg" if on else "muted"])


class Sidebar(tk.Frame):
    """Pages on top, the state of each service below, then the actions."""

    def __init__(self, parent, pages, on_page, services, actions):
        c = COLORS
        width = round(212 * max(1.0, float(parent.tk.call("tk", "scaling")) / 1.3333))
        super().__init__(parent, bg=c["panel"], width=width)
        self.pack_propagate(False)
        self.text_w = width - 52
        self.f_sub = tkfont.Font(family="Segoe UI", size=8)
        tk.Label(self, text="VieNeu-TTS", bg=c["panel"], fg=c["fg"], font=("Segoe UI Semibold", 14)).pack(
            anchor="w", padx=18, pady=(16, 12))
        self.rows = {}
        for i, (name, icon) in enumerate(pages):
            row = tk.Frame(self, bg=c["panel"], cursor="hand2")
            row.pack(fill="x")
            bar = tk.Frame(row, bg=c["panel"], width=3)
            bar.pack(side="left", fill="y")
            ic = tk.Label(row, text=icon, bg=c["panel"], fg=c["muted"], font=(ICON_FONT, 12), width=3)
            ic.pack(side="left", padx=(8, 2), pady=8)
            lab = tk.Label(row, text=name, bg=c["panel"], fg=c["muted"], font=("Segoe UI", 10), anchor="w")
            lab.pack(side="left", fill="x", expand=True)
            badge = tk.Label(row, text="", bg=c["panel"], fg=c["bad"], font=("Segoe UI Semibold", 9))
            badge.pack(side="right", padx=(0, 14))
            for w in (row, bar, ic, lab, badge):
                w.bind("<Button-1>", lambda _e, n=name: on_page(n))
                w.bind("<Enter>", lambda _e, n=name: self._hover(n, True))
                w.bind("<Leave>", lambda _e, n=name: self._hover(n, False))
            self.rows[name] = (row, bar, ic, lab, badge)
            parent.bind_all(f"<Control-Key-{i + 1}>", lambda _e, n=name: on_page(n))
        self.page = None

        self._heading("SERVICES")
        self.services = {}
        for name, link in services:
            row = tk.Frame(self, bg=c["panel"])
            row.pack(fill="x", padx=(18, 12), pady=3)
            dot = tk.Canvas(row, width=10, height=10, bg=c["panel"], highlightthickness=0)
            dot.create_oval(1, 1, 9, 9, fill=c["muted"], outline="", tags="d")
            dot.pack(side="left", anchor="n", pady=(5, 0))
            box = tk.Frame(row, bg=c["panel"])
            box.pack(side="left", fill="x", expand=True, padx=(8, 0))
            head = tk.Label(box, text=name + ("  ↗" if link else ""), bg=c["panel"], fg=c["fg"],
                            font=("Segoe UI", 9), anchor="w")
            sub = tk.Label(box, text="…", bg=c["panel"], fg=c["muted"], font=self.f_sub, anchor="w")
            head.pack(fill="x")
            sub.pack(fill="x")
            if link:
                for w in (head, sub):
                    w.configure(cursor="hand2")
                    w.bind("<Button-1>", lambda _e, fn=link: fn())
            self.services[name] = (dot, sub)

        foot = tk.Frame(self, bg=c["panel"])
        foot.pack(side="bottom", fill="x", padx=14, pady=(0, 14))
        for text, fn, style in actions:
            ttk.Button(foot, text=text, command=fn, style=style).pack(fill="x", pady=(6, 0))

    def _heading(self, text):
        tk.Label(self, text=text, bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 8)).pack(
            anchor="w", padx=18, pady=(18, 4))

    def _hover(self, name, on):
        if name != self.page:
            for w in self.rows[name]:
                w.configure(bg="#1c222b" if on else COLORS["panel"])

    def select(self, name):
        c, self.page = COLORS, name
        for n, (row, bar, ic, lab, badge) in self.rows.items():
            on = n == name
            for w in (row, bar, ic, lab, badge):
                w.configure(bg=c["raised"] if on else c["panel"])
            if on:
                bar.configure(bg=c["accent"])
            ic.configure(fg=c["accent"] if on else c["muted"])
            lab.configure(fg=c["fg"] if on else c["muted"])

    def badge(self, name, n: int):
        self.rows[name][4].configure(text=("99+" if n > 99 else str(n)) if n else "")

    def service(self, name, level, sub):
        dot, lab = self.services[name]
        dot.itemconfigure("d", fill=COLORS[level])
        lab.configure(text=fit(self.f_sub, sub, self.text_w))


class StatTile(tk.Canvas):
    """A number with its unit of context and a sparkline of the last minutes."""

    def __init__(self, parent, title, color):
        super().__init__(parent, height=86, width=120, bg=COLORS["panel"], highlightthickness=0)
        self.title, self.color = title, color
        self.f_small = tkfont.Font(family="Segoe UI", size=9)
        self.f_val = tkfont.Font(family="Segoe UI Semibold", size=17)
        self.data = ("…", "", [], None, "fg")
        self.bind("<Configure>", lambda _e: self._draw())

    def set(self, value, sub, points=(), top=None, level="fg"):
        """``points``: recent values, oldest first (None = no data); ``top``: the scale's maximum."""
        data = (value, sub, list(points), top, level)
        if data != self.data:
            self.data = data
            self._draw()

    def _draw(self):
        value, sub, pts, top, level = self.data
        c, w = COLORS, self.winfo_width()
        self.delete("all")
        self.create_text(14, 16, anchor="w", text=fit(self.f_small, self.title, w - 28), fill=c["muted"],
                         font=self.f_small)
        self.create_text(14, 42, anchor="w", text=value, fill=c[level], font=self.f_val)
        self.create_text(14, 69, anchor="w", text=fit(self.f_small, sub, w - 28), fill=c["muted"],
                         font=self.f_small)
        x0 = max(26 + self.f_val.measure(value), w * 0.5)
        x1, y0, y1 = w - 14, 28, 54
        known = [v for v in pts if v is not None]
        if len(known) < 2 or x1 - x0 < 24:
            return
        top = top or max(known) or 1
        step = (x1 - x0) / (len(pts) - 1)
        run = []
        for i, v in enumerate(pts + [None]):
            if v is not None:
                run += [x0 + i * step, y1 - (y1 - y0) * min(1.0, v / top)]
                continue
            if len(run) >= 4:
                self.create_polygon(run[0], y1, *run, run[-2], y1, fill=mix(c["panel"], self.color, 0.22), outline="")
                self.create_line(*run, fill=self.color, width=2)
            run = []


class TimeChart(tk.Canvas):
    """One measure over time: lines (sampled values) or dots (one per request), hover to read values."""
    PAD_L, PAD_R, PAD_T, PAD_B = 46, 16, 44, 24

    def __init__(self, parent, title, series, fmt, kind="line", top=None, ref=None, empty="no data yet"):
        super().__init__(parent, height=200, width=300, bg=COLORS["panel"], highlightthickness=0)
        self.title, self.series, self.fmt, self.kind = title, series, fmt, kind   # series: [(name, colour)]
        self.top, self.ref, self.empty = top, ref, empty                          # ref: (value, label)
        self.data, self.now, self.window, self.mouse = [[] for _ in series], time.time(), 300, None
        self.f = tkfont.Font(family="Segoe UI", size=8)
        self.f_title = tkfont.Font(family="Segoe UI Semibold", size=10)
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<Motion>", self._move)
        self.bind("<Leave>", self._leave)

    def set(self, data, now, window):
        self.data, self.now, self.window = data, now, window
        self.draw()

    def _move(self, e):
        self.mouse = e.x
        self._draw_hover()

    def _leave(self, _e):
        self.mouse = None
        self.delete("hover")

    def _box(self):
        return self.PAD_L, self.PAD_T, self.winfo_width() - self.PAD_R, self.winfo_height() - self.PAD_B

    def _x(self, t):
        x0, _, x1, _ = self._box()
        return x1 - (x1 - x0) * (self.now - t) / self.window

    def _y(self, v):
        _, y0, _, y1 = self._box()
        return y1 - (y1 - y0) * min(1.0, v / self._max)

    def draw(self):
        c = COLORS
        self.delete("all")
        x0, y0, x1, y1 = self._box()
        if x1 - x0 < 60 or y1 - y0 < 30:
            return
        t0 = self.now - self.window
        self.shown = [bucket_max(d, t0, self.now, 400) if self.kind == "line" else [p for p in d if p[0] >= t0]
                      for d in self.data]
        known = [v for d in self.shown for _, v in d if v is not None]
        self._max = self.top or nice_max(max(known + ([self.ref[0] * 1.2] if self.ref else [])) if known else 1)
        self.create_text(14, 18, anchor="w", text=self.title, fill=c["fg"], font=self.f_title)
        x = x1                                              # legend, right to left, when there is a choice
        if len(self.series) > 1:
            for name, color in reversed(self.series):
                self.create_text(x, 18, anchor="e", text=name, fill=c["muted"], font=self.f)
                x -= self.f.measure(name) + 18
                self.create_line(x, 18, x + 12, 18, fill=color, width=3)
                x -= 14
        for k in range(3):
            v = self._max * k / 2
            y = self._y(v)
            self.create_line(x0, y, x1, y, fill=c["line"])
            self.create_text(x0 - 8, y, anchor="e", text=self.fmt(v), fill=c["muted"], font=self.f)
        for k in range(5):
            t = self.now - self.window * (1 - k / 4)
            self.create_text(self._x(t), y1 + 13, anchor="w" if k == 0 else "e" if k == 4 else "center",
                             text=time.strftime("%H:%M", time.localtime(t)) if k < 4 else "now", fill=c["muted"],
                             font=self.f)
        if self.ref:
            y = self._y(self.ref[0])
            self.create_line(x0, y, x1, y, fill=c["muted"], dash=(4, 4))
            self.create_text(x0 + 6, y - 9, anchor="w", text=self.ref[1], fill=c["muted"], font=self.f)
        if not known:
            self.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=self.empty, fill=c["muted"], font=self.f)
        for (_, color), pts in zip(self.series, self.shown):
            if self.kind == "dots":
                for t, v in pts:
                    if v is not None:
                        x, y = self._x(t), self._y(v)
                        self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline=c["panel"])
                continue
            run = []
            for t, v in pts + [(0, None)]:
                if v is not None:
                    run += [self._x(t), self._y(v)]
                    continue
                if len(run) >= 4:
                    if len(self.series) == 1:
                        self.create_polygon(run[0], y1, *run, run[-2], y1, fill=mix(c["panel"], color, 0.15),
                                            outline="")
                    self.create_line(*run, fill=color, width=2)
                run = []
        self._draw_hover()

    def _draw_hover(self):
        self.delete("hover")
        c = COLORS
        x0, y0, x1, y1 = self._box()
        if self.mouse is None or not x0 <= self.mouse <= x1 or not any(getattr(self, "shown", ())):
            return
        near = [min((p for p in d if p[1] is not None), key=lambda p: abs(self._x(p[0]) - self.mouse), default=None)
                for d in self.shown]
        best = min((p for p in near if p), key=lambda p: abs(self._x(p[0]) - self.mouse), default=None)
        if best is None or abs(self._x(best[0]) - self.mouse) > 40:
            return
        x = self._x(best[0])
        self.create_line(x, y0, x, y1, fill=c["muted"], tags="hover")
        rows = [(time.strftime("%H:%M:%S", time.localtime(best[0])), None)]
        for (name, color), p in zip(self.series, near):
            if p and abs(p[0] - best[0]) < max(5, self.window / 200):
                self.create_oval(x - 4, self._y(p[1]) - 4, x + 4, self._y(p[1]) + 4, fill=color, outline=c["fg"],
                                 tags="hover")
                rows.append((f"{name}  {self.fmt(p[1])}", color))
        w = max(self.f.measure(t) for t, _ in rows) + 32
        bx = x + 10 if x + 10 + w < x1 else x - 10 - w
        self.create_rectangle(bx, y0, bx + w, y0 + 10 + 16 * len(rows), fill=c["raised"], outline=c["line"],
                              tags="hover")
        for i, (text, color) in enumerate(rows):
            y = y0 + 13 + 16 * i
            if color:
                self.create_line(bx + 8, y, bx + 18, y, fill=color, width=3, tags="hover")
            self.create_text(bx + (24 if color else 8), y, anchor="w", text=text,
                             fill=c["fg"] if color else c["muted"], font=self.f, tags="hover")
