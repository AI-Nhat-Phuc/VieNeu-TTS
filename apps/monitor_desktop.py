"""
VieNeu-TTS Monitor — a small desktop app (Tkinter, Windows) for a self-hosted
``apps/openai_speech.py`` server: an animated Live view of what the server is
doing (``apps/monitor_live.py``, from ``/debug/activity``), a Studio to make audio by
hand and the Falevon narration library (``apps/monitor_audio.py``), the ElevenLabs budget and
voices (``apps/monitor_eleven.py``), service states, stat
tiles, performance charts, the server / tunnel / watchdog logs, and buttons to restart
things (look and widgets: ``apps/monitor_ui.py``). Ctrl+1…6 switch pages, Ctrl+F finds in the logs.

    .venv\\Scripts\\pythonw.exe -m apps.monitor_desktop \\
        --logs E:\\vieneu-logs --public-url https://tts.example.com --task VieNeu-TTS

It reads ``<logs>/server.err.log`` + ``server.out.log`` (app log + access log),
``tunnel.err.log`` and ``watchdog.log`` (the files a watchdog script writes when
it runs the server and ``cloudflared``) and
polls ``<local-url>/health`` and ``<public-url>/health``. Restart buttons kill
the process and rely on that watchdog to start it again; Start/Stop drive the
Windows scheduled task. Nothing here needs admin rights or extra packages.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import http.client
import json
import os
import re
import subprocess
import threading
import time
import tkinter as tk
import urllib.parse
import urllib.request
from ctypes import wintypes
from tkinter import messagebox, ttk

from apps.monitor_audio import LibraryTab, StudioTab, WorldNames, style_trees
from apps.monitor_eleven import ElevenTab
from apps.monitor_live import LiveView, eleven_budget
from apps.monitor_ui import (COLORS, Segmented, Sidebar, StatTile, TimeChart, apply_style, dress_window, median,
                             overall)

HISTORY_S = 3 * 3600     # how far back the charts go
POLL_S = 2.0
LOG_TAIL_BYTES = 200_000
NO_WINDOW = 0x08000000   # CREATE_NO_WINDOW for helper processes


# ── system metrics (no psutil) ────────────────────────────────────────────────
class _FT(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


class _MEM(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class SystemStats:
    def __init__(self):
        self._prev = self._times()

    @staticmethod
    def _times():
        idle, kern, user = _FT(), _FT(), _FT()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
        v = lambda f: (f.hi << 32) | f.lo
        return v(idle), v(kern) + v(user)          # kernel time includes idle

    def cpu(self) -> float:
        idle, total = self._times()
        d_idle, d_total = idle - self._prev[0], total - self._prev[1]
        self._prev = (idle, total)
        return 100.0 * (1 - d_idle / d_total) if d_total > 0 else 0.0

    @staticmethod
    def ram():
        m = _MEM()
        m.dwLength = ctypes.sizeof(_MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.dwMemoryLoad, (m.ullTotalPhys - m.ullAvailPhys) / 2**30, m.ullTotalPhys / 2**30


class _PdhValue(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("pad", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _PdhValue)]


class _DxgiDesc(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                ("LuidLow", wintypes.DWORD), ("LuidHigh", wintypes.LONG), ("Flags", ctypes.c_uint)]


def _com_call(obj, index, restype, *args):
    """Call vtable slot ``index`` of a COM object pointer."""
    fn = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents[index]
    argtypes = [ctypes.c_void_p if type(a).__name__ == "CArgObject" else type(a) for a in args]  # byref() -> pointer
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn)(obj, *args)


def dxgi_adapters() -> dict:
    """``{"luid_0x…_0x…": (name, dedicated VRAM bytes)}`` for the hardware adapters (DXGI, no admin)."""
    out = {}
    try:
        iid = (ctypes.c_byte * 16).from_buffer_copy(          # IID_IDXGIFactory1 770aae78-f26f-4dba-a829-253c83d1b387
            bytes.fromhex("78ae0a776ff2ba4da829253c83d1b387"))
        factory = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return out
        i = 0
        while True:
            adapter = ctypes.c_void_p()
            if _com_call(factory, 12, ctypes.c_long, ctypes.c_uint(i), ctypes.byref(adapter)) != 0:  # EnumAdapters1
                break
            d = _DxgiDesc()
            if _com_call(adapter, 10, ctypes.c_long, ctypes.byref(d)) == 0 and not d.Flags & 2:  # GetDesc1, skip software
                out["luid_0x%08X_0x%08X" % (d.LuidHigh & 0xFFFFFFFF, d.LuidLow)] = (d.Description,
                                                                                    d.DedicatedVideoMemory)
            _com_call(adapter, 2, ctypes.c_ulong)                                                  # Release
            i += 1
        _com_call(factory, 2, ctypes.c_ulong)
    except Exception:
        pass
    return out


class GpuStats:
    """GPU load and VRAM from the Windows "GPU Engine" / "GPU … Memory" performance counters
    (what Task Manager shows; works for AMD/Intel/NVIDIA, needs Windows 10 1709+)."""

    COUNTERS = {"engine": r"\GPU Engine(*)\Utilization Percentage",
                "adapter": r"\GPU Adapter Memory(*)\Dedicated Usage",
                "process": r"\GPU Process Memory(*)\Dedicated Usage"}

    def __init__(self):
        self.adapters = dxgi_adapters()
        self.ok, self.pdh, self.query, self.handles = False, None, wintypes.HANDLE(), {}
        try:
            self.pdh = ctypes.windll.pdh
            if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) != 0:
                return
            for key, path in self.COUNTERS.items():
                h = wintypes.HANDLE()
                if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(h)) != 0:
                    return
                self.handles[key] = h
            self.pdh.PdhCollectQueryData(self.query)            # utilization is a rate: needs two samples
            self.ok = True
        except Exception:
            pass

    def _values(self, key):
        size, n = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = 0x200 | 0x8000                                    # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        self.pdh.PdhGetFormattedCounterArrayW(self.handles[key], fmt, ctypes.byref(size), ctypes.byref(n), None)
        if not size.value:
            return []
        buf = (ctypes.c_byte * size.value)()
        if self.pdh.PdhGetFormattedCounterArrayW(self.handles[key], fmt, ctypes.byref(size), ctypes.byref(n),
                                                 buf) != 0:
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_PdhItem))
        return [(items[i].szName, items[i].FmtValue.doubleValue) for i in range(n.value)
                if items[i].FmtValue.CStatus in (0, 1)]         # PDH_CSTATUS_VALID_DATA / NEW_DATA

    def sample(self, pids=()) -> dict | None:
        """Busiest adapter: ``{name, util, engine, used, total, proc}`` (bytes; ``proc`` = VRAM of ``pids``)."""
        if not self.ok or self.pdh.PdhCollectQueryData(self.query) != 0:
            return None
        used = dict(self._values("adapter"))                    # luid_…_phys_0 -> bytes
        if not used:
            return None
        engines = collections.defaultdict(float)                # (luid, engine type) -> % summed over processes
        for name, v in self._values("engine"):
            m = re.search(r"(luid_\w+?_phys_\d+).*engtype_(.*)$", name)
            if m:
                engines[(m.group(1), m.group(2))] += v
        inst = max(used, key=lambda k: (k.rsplit("_phys", 1)[0] in self.adapters, used[k]))
        luid = inst.rsplit("_phys", 1)[0]
        util, engine = max(((v, e) for (l, e), v in engines.items() if l == inst), default=(0.0, ""))
        want = {f"pid_{p}_" for p in pids}
        proc = sum(v for name, v in self._values("process")
                   if inst in name and any(name.startswith(w) for w in want))
        name, total = self.adapters.get(luid, ("GPU", 0))
        return {"name": name, "util": min(util, 100.0), "engine": engine, "used": used[inst],
                "total": total, "proc": proc}


# ── helpers ───────────────────────────────────────────────────────────────────
def http_json(url: str, timeout: float = 4.0, headers: dict | None = None):
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "vieneu-monitor",
                                                                         **(headers or {})}),
                                    timeout=timeout) as r:
            return json.loads(r.read().decode()), (time.perf_counter() - t) * 1000, None
    except Exception as e:  # unreachable, 5xx, tunnel 502 ...
        return None, None, str(getattr(e, "code", "") or e)[:80]


class KeepAliveJSON:
    """GET JSON over one kept-open connection, like a real client that reuses it.

    A fresh urlopen per poll paid DNS + TCP + TLS to the Cloudflare edge every
    time (0.4-1.5 s from a busy desktop), so the card showed the handshake, not
    the tunnel: over a reused connection /health comes back in ~0.1 s."""

    def __init__(self, base: str):
        u = urllib.parse.urlsplit(base)
        self._cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        self._host, self._prefix = u.netloc, u.path.rstrip("/")
        self._conn = None

    def __call__(self, path: str, timeout: float = 4.0):
        t = time.perf_counter()
        for attempt in (0, 1):            # a connection the edge closed while idle: open a new one once
            try:
                if self._conn is None:
                    self._conn = self._cls(self._host, timeout=timeout)
                self._conn.timeout = timeout
                self._conn.request("GET", self._prefix + path, headers={"User-Agent": "vieneu-monitor"})
                r = self._conn.getresponse()
                body = r.read()
                if r.status >= 400:
                    return None, None, str(r.status)
                return json.loads(body.decode()), (time.perf_counter() - t) * 1000, None
            except Exception as e:  # unreachable, tunnel down ...
                if self._conn is not None:
                    self._conn.close()
                self._conn = None
                if attempt:
                    return None, None, str(e)[:80]
                t = time.perf_counter()


def api_key(explicit: str | None = None) -> str:
    """The server's key: --api-key, else VIENEU_API_KEY, else the repo's .env (what serve_public.ps1 reads)."""
    if explicit or os.environ.get("VIENEU_API_KEY"):
        return explicit or os.environ["VIENEU_API_KEY"]
    env = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    try:
        with open(env, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k.strip() == "VIENEU_API_KEY":
                    return v.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def run_ps(cmd: str, timeout: float = 20) -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                           timeout=timeout, creationflags=NO_WINDOW)
        return (r.stdout or r.stderr).strip()
    except Exception as e:
        return str(e)


def kill_matching(pattern: str) -> str:
    """Kill processes whose command line matches ``pattern`` (the watchdog restarts them)."""
    return run_ps("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '%s' -and "
                  "$_.ProcessId -ne $PID } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; "
                  "$_.ProcessId }" % pattern)


def server_pids() -> list[int]:
    """PIDs of the running ``apps.openai_speech`` processes (for their VRAM)."""
    out = run_ps("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { "
                 "$_.CommandLine -match 'apps.openai_speech' } | ForEach-Object { $_.ProcessId }")
    return [int(x) for x in out.split() if x.isdigit()]


def process_alive(image: str) -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}", "/NH"], capture_output=True,
                             text=True, timeout=5, creationflags=NO_WINDOW).stdout
        return image.lower() in out.lower()
    except Exception:
        return False


class LogTail:
    """Incremental reader of a growing (or truncated/recreated) log file."""

    def __init__(self, path: str):
        self.path, self.pos, self.partial = path, 0, b""

    def read_new(self) -> str:
        """Complete new lines since the last call (a line still being written waits)."""
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return ""
        skip = False
        if size < self.pos:              # rotated / recreated
            self.pos, self.partial = 0, b""
        if self.pos == 0 and size > LOG_TAIL_BYTES:
            self.pos = size - LOG_TAIL_BYTES
            skip = True                  # we land inside a line: drop its rest
        if size == self.pos:
            return ""
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        self.pos += len(data)            # what was read, not the size seen before (the file grows)
        if skip:
            data = data[data.find(b"\n") + 1:]
        data, nl = self.partial + data, data.rfind(b"\n")
        if nl < 0:
            self.partial = data
            return ""
        cut = len(self.partial) + nl + 1
        data, self.partial = data[:cut], data[cut:]
        return data.decode("utf-8", errors="replace")


ACCESS_RE = re.compile(r'"(GET|POST|DELETE|PUT) (\S+) HTTP/[\d.]+" (\d{3})')
MARK = "── "             # the monitor's own marker lines (always shown)
DONE_RE = re.compile(r" done: ttfa=(\S+) .*?rtf=(\S+)")
STAMP_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
POLLING = ("/health", "/debug/activity", "/debug/elevenlabs")     # what this monitor and the watchdog ask for all the time


def is_polling(line: str) -> bool:
    m = ACCESS_RE.search(line)
    return bool(m) and m.group(2).split("?")[0] in POLLING


def parse_done(line: str):
    """``(time, first audio ms, speed × real time)`` of a "done" log line, else None.

    The time is the line's own stamp: a log loaded at start is history, not "just now".
    Speed is None for an answer that was not generated here (cache, another engine: rtf 0.00)."""
    m = DONE_RE.search(line)
    if not m:
        return None
    def num(v):
        try:
            return float(v.removesuffix("ms"))
        except ValueError:                     # "-", "None"
            return None
    stamp, rtf = STAMP_RE.match(line), num(m.group(2))
    t = time.mktime(time.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S")) if stamp else time.time()
    return t, num(m.group(1)), 1 / rtf if rtf and rtf >= 0.02 else None


def log_level(line: str) -> str:
    """Text tag of a log line: mark, err, warn, ok or none."""
    if line.startswith(MARK):
        return "mark"
    l = line.lower()
    if "error" in l or "traceback" in l or " err " in l or "exited" in l or '" 5' in line:
        return "err"
    if "warn" in l or " wrn " in l or '" 4' in line:         # warnings, 4xx responses
        return "warn"
    if "✅" in line or "registered tunnel connection" in l or "ready in" in l:
        return "ok"
    return ""


# ── UI ────────────────────────────────────────────────────────────────────────
PAGES = [("Live", "\ue9d9"), ("Studio", "\ue720"), ("Falevon", "\ue8f1"),
         ("ElevenLabs", "\ue753"), ("Performance", "\ue9d2"),
         ("Logs", "\ue8a5")]
RANGES = {"5 min": 300, "30 min": 1800, "3 hours": HISTORY_S}
SPARK_S = 300            # what the tiles' sparklines cover


class Monitor(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.title("VieNeu-TTS Monitor")
        w, h = min(1440, self.winfo_screenwidth() - 40), min(900, self.winfo_screenheight() - 90)
        self.geometry(f"{w}x{h}")
        self.minsize(1080, 680)
        self.configure(bg=COLORS["bg"])
        self.sys = SystemStats()
        self.gpu = GpuStats()
        self.hist = collections.deque()          # (t, active or None, max, cpu %, gpu % or None)
        self.req_done = collections.deque(maxlen=5000)    # (time, first audio ms, speed) per finished request
        self.req_codes = collections.Counter()            # HTTP status of the requests that are not polling
        self.state = {}
        self.activity, self.activity_err, self._activity_seen = None, None, None
        self._public_seen = None
        self._public_get = KeepAliveJSON(self.args.public_url)
        self._key = api_key(args.api_key)
        self.page, self.window = None, RANGES["5 min"]
        self.unseen_errors, self._logs_loaded = 0, False
        style_trees(apply_style(self), COLORS)
        self._build()
        dress_window(self)
        j = lambda fn: LogTail(os.path.join(args.logs, fn))
        self.tails = {"Server": [j("server.err.log"), j("server.out.log")],
                      "Tunnel": [j("tunnel.err.log")], "Watchdog": [j("watchdog.log")]}
        self.show_page("Live")
        threading.Thread(target=self._poll_loop, daemon=True).start()
        threading.Thread(target=self._activity_loop, daemon=True).start()
        self.after(500, self._tick)
        self._last_frame = time.perf_counter()
        self.after(100, self._animate)

    # layout
    def _build(self):
        open_health = lambda: os.startfile(self.args.public_url + "/health")
        self.side = Sidebar(self, PAGES, self.show_page,
                            [("Speech server", None), ("Public URL", open_health), ("Cloudflare tunnel", None),
                             ("Auto-start task", None), ("ElevenLabs", lambda: self.show_page("ElevenLabs"))],
                            [("Restart server", self._restart_server, "TButton"),
                             ("Restart tunnel", self._restart_tunnel, "TButton"),
                             ("Start task", self._start_task, "TButton"),
                             ("Stop all", self._stop_all, "Danger.TButton")])
        self.side.pack(side="left", fill="y")
        main = ttk.Frame(self, padding=(16, 12, 16, 14))
        main.pack(side="left", fill="both", expand=True)

        head = ttk.Frame(main)
        head.pack(fill="x", pady=(0, 10))
        self.status_dot = tk.Canvas(head, width=14, height=14, bg=COLORS["bg"], highlightthickness=0)
        self.status_dot.create_oval(1, 1, 13, 13, fill=COLORS["muted"], outline="", tags="d")
        self.status_dot.pack(side="left", pady=(3, 0))
        self.l_status = ttk.Label(head, text="Checking…", font=("Segoe UI Semibold", 13))
        self.l_status.pack(side="left", padx=(8, 0))
        self.l_action = ttk.Label(head, text="", foreground=COLORS["muted"])
        self.l_action.pack(side="right")

        tiles = ttk.Frame(main)
        tiles.pack(fill="x", pady=(0, 12))
        self.tiles = {}
        for i, (key, title, color) in enumerate((("streams", "Streams in use", "accent"),
                                                 ("ttfa", "First audio", "accent"),
                                                 ("speed", "Speed vs real time", "accent"),
                                                 ("cpu", "CPU", "cpu"), ("gpu", "GPU", "gpu"))):
            tiles.columnconfigure(i, weight=1, uniform="tile")
            t = self.tiles[key] = StatTile(tiles, title, COLORS[color])
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 5, 0 if i == 4 else 5))

        body = ttk.Frame(main)
        body.pack(fill="both", expand=True)
        self.pages = {}
        live = self.pages["Live"] = ttk.Frame(body)
        self.live_canvas = tk.Canvas(live, bg=COLORS["bg"], highlightthickness=0)
        self.live_canvas.pack(fill="both", expand=True)
        self.live = LiveView(self.live_canvas, COLORS, self.args.public_url.split("//")[-1], WorldNames().get)
        self.studio = self.pages["Studio"] = StudioTab(body, COLORS, self.args.local_url, self._key)
        self.library = self.pages["Falevon"] = LibraryTab(body, COLORS)
        self.eleven = self.pages["ElevenLabs"] = ElevenTab(body, COLORS, self.live.world_name)
        self._build_performance(body)
        self._build_logs(body)

    def _build_performance(self, body):
        page = self.pages["Performance"] = ttk.Frame(body)
        bar = ttk.Frame(page)
        bar.pack(fill="x", pady=(0, 10))
        Segmented(bar, list(RANGES), self._set_range).pack(side="left")
        self.l_reqs = ttk.Label(bar, text="", foreground=COLORS["muted"])
        self.l_reqs.pack(side="right")
        grid = ttk.Frame(page)
        grid.pack(fill="both", expand=True)
        pct, blue = (lambda v: f"{v:.0f}%"), COLORS["accent"]
        self.charts = {
            "streams": TimeChart(grid, "Streams in use", [("Streams", blue)], lambda v: f"{v:g}"),
            "load": TimeChart(grid, "Processor load", [("CPU", COLORS["cpu"]), ("GPU", COLORS["gpu"])], pct, top=100),
            "ttfa": TimeChart(grid, "First audio, per request", [("First audio", blue)],
                              lambda v: f"{v:.0f} ms" if v < 1000 else f"{v / 1000:.1f} s", kind="dots",
                              empty="no requests in this period"),
            "speed": TimeChart(grid, "Speed, per request", [("Speed", blue)], lambda v: f"{v:.1f}×", kind="dots",
                               ref=(1.0, "real time"), empty="no requests in this period")}
        for i, ch in enumerate(self.charts.values()):
            grid.rowconfigure(i // 2, weight=1, uniform="r")
            grid.columnconfigure(i % 2, weight=1, uniform="c")
            ch.grid(row=i // 2, column=i % 2, sticky="nsew", padx=(0, 5) if i % 2 == 0 else (5, 0),
                    pady=(0, 5) if i < 2 else (5, 0))

    def _build_logs(self, body):
        logs = self.pages["Logs"] = ttk.Frame(body)
        filt = ttk.Frame(logs)
        filt.pack(fill="x", pady=(0, 8))
        self.log_source = Segmented(filt, ["Server", "Tunnel", "Watchdog"], self._show_log)
        self.log_source.pack(side="left")
        self.log_level = Segmented(filt, ["All", "Warnings", "Errors"], lambda _n: self._refilter())
        self.log_level.pack(side="left", padx=10)
        ttk.Label(filt, text="Find", foreground=COLORS["muted"]).pack(side="left")
        self.filter = tk.StringVar()
        self.e_filter = ttk.Entry(filt, textvariable=self.filter, width=24)
        self.e_filter.pack(side="left", padx=(6, 0))
        self.e_filter.bind("<Escape>", lambda _e: self.filter.set(""))
        self.filter.trace_add("write", lambda *_: self._refilter())
        self.bind_all("<Control-f>", lambda _e: (self.show_page("Logs"), self.e_filter.focus_set()))
        ttk.Button(filt, text="Open folder", command=lambda: os.startfile(self.args.logs)).pack(side="right")
        ttk.Button(filt, text="Clear view", command=self._clear_logs).pack(side="right", padx=6)
        opts = ttk.Frame(logs)
        opts.pack(side="bottom", fill="x", pady=(8, 0))
        self.autoscroll = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Follow new lines", variable=self.autoscroll).pack(side="left")
        self.hide_polling = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Hide status checks (/health, /debug/…)", variable=self.hide_polling,
                        command=self._refilter).pack(side="left", padx=16)
        self.log_box = ttk.Frame(logs)
        self.log_box.pack(fill="both", expand=True)
        self.texts, self.lines, self.log_frames = {}, {}, {}
        for name in ("Server", "Tunnel", "Watchdog"):
            frame = self.log_frames[name] = ttk.Frame(self.log_box)
            t = tk.Text(frame, bg=COLORS["field"], fg="#c3cad4", insertbackground=COLORS["fg"], wrap="none",
                        font=("Consolas", 10), borderwidth=0, highlightthickness=0, padx=12, pady=8, spacing1=1,
                        spacing3=1, selectbackground="#264f78")
            sy = ttk.Scrollbar(frame, orient="vertical", command=t.yview)
            sx = ttk.Scrollbar(frame, orient="horizontal", command=t.xview)
            t.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
            sy.pack(side="right", fill="y")
            sx.pack(side="bottom", fill="x")
            t.pack(fill="both", expand=True)
            t.tag_configure("err", foreground="#ff8a80")
            t.tag_configure("warn", foreground="#e3b341")
            t.tag_configure("ok", foreground=COLORS["ok"])
            t.tag_configure("mark", foreground=COLORS["muted"])
            t.tag_configure("hit", background="#5a4a12", foreground="#ffffff")
            self.texts[name], self.lines[name] = t, collections.deque(maxlen=20000)
        self._show_log("Server")

    def show_page(self, name):
        if name == self.page:
            return
        if self.page:
            self.pages[self.page].pack_forget()
        self.page = name
        self.pages[name].pack(fill="both", expand=True)
        self.side.select(name)
        if name == "Logs":
            self.unseen_errors = 0
            self.side.badge("Logs", 0)
        elif name == "Performance":
            self._draw_charts(time.time())
        elif name == "ElevenLabs":
            self.eleven.show(self.state.get("eleven"), self.state.get("eleven_err"))

    def _set_range(self, name):
        self.window = RANGES[name]
        self._draw_charts(time.time())

    def _show_log(self, name):
        for n, f in self.log_frames.items():
            f.pack_forget()
        self.log_frames[name].pack(fill="both", expand=True)

    # background polling (network / processes), results go to self.state
    def _poll_loop(self):
        n = 0
        while True:
            st = {}
            st["local"], st["local_ms"], st["local_err"] = http_json(self.args.local_url + "/health", 3)
            if n % 3 == 0 or "public" not in self.state:
                st["public"], st["public_ms"], st["public_err"] = self._public_get("/health", 8)
                st["public_t"] = time.time()
            else:
                st.update({k: self.state.get(k) for k in ("public", "public_ms", "public_err", "public_t")})
            if n % 5 == 0 or "task" not in self.state:
                st["task"] = run_ps(f"(Get-ScheduledTask -TaskName '{self.args.task}' -ErrorAction "
                                    f"SilentlyContinue).State") or "not found"
                st["tunnel_proc"] = process_alive("cloudflared.exe")
                st["server_pids"] = server_pids()
            else:
                st.update({k: self.state.get(k) for k in ("task", "tunnel_proc", "server_pids")})
            st["eleven"], _, st["eleven_err"] = http_json(self.args.local_url + "/debug/elevenlabs", 3, self._auth())
            self.state = st
            n += 1
            time.sleep(POLL_S)

    def _auth(self):
        return {"Authorization": f"Bearer {self._key}"} if self._key else None

    def _activity_loop(self):
        """What the server is doing, twice a second (local only; carries the request texts)."""
        while True:
            body, _, err = http_json(self.args.local_url + "/debug/activity", 2, self._auth())
            if body is not None:
                self.activity, self.activity_err = body, None
            else:
                self.activity_err = {"404": "This server has no /debug/activity yet: restart it after updating "
                                            "(Restart server).",
                                     "401": "The server wants an API key: set VIENEU_API_KEY in .env or pass "
                                            "--api-key."}.get(err, f"Server unreachable ({err}).")
            time.sleep(0.5 if body is not None else 3)

    # animation (Live tab): ~25 fps while visible, idle otherwise
    def _animate(self):
        delay = 250
        try:
            now = time.perf_counter()
            dt, self._last_frame = min(0.1, now - self._last_frame), now
            snap = self.activity
            if snap is not None and snap is not self._activity_seen:
                self._activity_seen = snap
                self.live.update(snap)
            elif self.activity_err:
                self.live.set_error(self.activity_err)
            if self.state.get("public_t") != self._public_seen:
                self._public_seen = self.state.get("public_t")
                if self.state.get("public"):
                    self.live.ping()
                    self.live.ping_t = self.live.t
            if self.wm_state() != "iconic" and self.page == "Live":
                delay = 60 if self.live.frame(dt) else 100     # ~16 fps while things move, 10 when idle
        finally:
            self.after(delay, self._animate)

    # UI tick: status, tiles, charts, logs
    def _tick(self):
        try:
            self._tick_once()
        finally:                          # one bad sample must not stop the updates for good
            self.after(int(POLL_S * 1000), self._tick)

    def _tick_once(self):
        st, now = self.state, time.time()
        h, p = st.get("local"), st.get("public")
        level, sentence = overall(st)
        self.status_dot.itemconfigure("d", fill=COLORS[level])
        self.l_status.configure(text=sentence)
        if st:
            ms = lambda key: f"{st.get(key) or 0:.0f} ms"
            self.side.service("Speech server", ("ok" if h.get("status") == "ok" else "bad") if h else "bad",
                              f"{h.get('backend', '')} · answers in {ms('local_ms')}" if h
                              else f"down · {st.get('local_err') or ''}")
            host = self.args.public_url.split("//")[-1]
            self.side.service("Public URL", "ok" if p else "bad",
                              f"{host} · {ms('public_ms')}" if p else f"unreachable · {st.get('public_err') or ''}")
            alive = st.get("tunnel_proc")
            self.side.service("Cloudflare tunnel", "ok" if alive and p else ("warn" if alive else "bad"),
                              "running" if alive else "stopped")
            task = st.get("task") or "?"
            self.side.service("Auto-start task", "ok" if task == "Running" else ("warn" if task == "Ready" else "bad"),
                              f"{task} · {self.args.task}")
            eleven = st.get("eleven")
            self.side.service("ElevenLabs", *eleven_budget(eleven))
            self.live.eleven = eleven
            if self.page == "ElevenLabs":
                self.eleven.show(eleven, st.get("eleven_err"))

        cpu = self.sys.cpu()
        load, used, total = self.sys.ram()
        g = self.gpu.sample(st.get("server_pids") or ())
        self.live.set_system(cpu, g["util"] if g else None, g["name"] if g else None)
        self.hist.append((now, h.get("active", 0) if h else None, h.get("max_streams", 0) if h else 0, cpu,
                          g["util"] if g else None))
        while self.hist and now - self.hist[0][0] > HISTORY_S:
            self.hist.popleft()
        self._read_logs()

        recent = [r for r in self.hist if now - r[0] <= SPARK_S]
        cap = max([r[2] for r in recent] + [1])
        self.tiles["streams"].set(f"{h.get('active', 0)} of {h.get('max_streams', '?')}" if h else "—",
                                  f"{h.get('waiting', 0)} waiting" if h else "server down",
                                  [r[1] for r in recent], cap, "fg" if h else "bad")
        last = list(self.req_done)[-20:]
        ttfa, speed = median(r[1] for r in last), median(r[2] for r in last)
        note = f"median of last {len(last)}" if last else "no requests yet"
        self.tiles["ttfa"].set("—" if ttfa is None else f"{ttfa:.0f} ms", note, [r[1] for r in last])
        self.tiles["speed"].set("—" if speed is None else f"{speed:.1f}×", note, [r[2] for r in last if r[2]], None,
                                "warn" if speed is not None and speed < 1 else "fg")
        self.tiles["cpu"].set(f"{cpu:.0f}%", f"RAM {used:.1f} of {total:.1f} GB ({load}%)", [r[3] for r in recent], 100,
                              "warn" if cpu >= 85 else "fg")
        if g:
            gb = lambda b: f"{b / 2**30:.1f}"
            hot = g["total"] and g["used"] > 0.9 * g["total"]
            vram = f"VRAM {gb(g['used'])}" + (f" of {gb(g['total'])}" if g["total"] else "") + " GB"
            self.tiles["gpu"].set(f"{g['util']:.0f}%", f"{vram} · TTS {gb(g['proc'])}", [r[4] for r in recent], 100,
                                  "warn" if g["util"] >= 90 or hot else "fg")
        else:
            self.tiles["gpu"].set("—", "no GPU counters")
        if self.page == "Performance":
            self._draw_charts(now)

    def _draw_charts(self, now):
        hist, done, win = list(self.hist), list(self.req_done), self.window
        self.charts["streams"].top = max([r[2] for r in hist] + [1])
        for key, data in (("streams", [[(r[0], r[1]) for r in hist]]),
                          ("load", [[(r[0], r[3]) for r in hist], [(r[0], r[4]) for r in hist]]),
                          ("ttfa", [[(r[0], r[1]) for r in done]]), ("speed", [[(r[0], r[2]) for r in done]])):
            self.charts[key].set(data, now, win)
        n = sum(1 for r in done if now - r[0] <= win)
        codes = " · ".join(f"HTTP {c}: {k}" for c, k in sorted(self.req_codes.items()))
        self.l_reqs.configure(text=f"{n} speech request{'' if n == 1 else 's'} in this period"
                                   + (f"   |   loaded log: {codes}" if codes else ""))

    # logs
    def _visible(self, line: str, filt: str) -> bool:
        level = log_level(line)
        if level == "mark":
            return True
        if self.hide_polling.get() and level not in ("err", "warn") and is_polling(line):
            return False
        want = self.log_level.value
        if (want == "Errors" and level != "err") or (want == "Warnings" and level not in ("err", "warn")):
            return False
        return not filt or filt in line.lower()

    def _insert(self, t: tk.Text, line: str, filt: str):
        start = t.index("end-1c")
        t.insert("end", line + "\n", log_level(line))
        at = line.lower().find(filt) if filt else -1
        if at >= 0:
            t.tag_add("hit", f"{start}+{at}c", f"{start}+{at + len(filt)}c")

    def _read_logs(self):
        filt = self.filter.get().lower()
        for name, tails in self.tails.items():
            data = "".join(t.read_new() for t in tails)
            if not data:
                continue
            t = self.texts[name]
            for line in data.splitlines():
                if name == "Server":
                    self._account(line)
                if self._logs_loaded and name != "Tunnel" and log_level(line) == "err":
                    self.unseen_errors += 1
                self.lines[name].append(line)
                if self._visible(line, filt):
                    self._insert(t, line, filt)
            if int(float(t.index("end-1c").split(".")[0])) > 6000:
                t.delete("1.0", "1000.0")
            if self.autoscroll.get():
                t.see("end")
        self._logs_loaded = True             # what was in the files before is history, not news
        if self.page == "Logs":
            self.unseen_errors = 0
        self.side.badge("Logs", self.unseen_errors)

    def _account(self, line: str) -> None:
        m = ACCESS_RE.search(line)
        if m and not is_polling(line):
            self.req_codes[m.group(3)] += 1
        done = parse_done(line)
        if done:
            self.req_done.append(done)

    def _refilter(self):
        filt = self.filter.get().lower()
        for name, t in self.texts.items():
            t.delete("1.0", "end")
            for line in [x for x in self.lines[name] if self._visible(x, filt)][-5000:]:
                self._insert(t, line, filt)
            t.see("end")

    def _clear_logs(self):
        mark = f"{MARK}cleared at {time.strftime('%H:%M:%S')}, new lines appear below ──"
        for name, t in self.texts.items():
            t.delete("1.0", "end")
            self.lines[name].clear()
            self.lines[name].append(mark)
            t.insert("end", mark + "\n", "mark")

    # actions (in a thread so the UI never blocks)
    def _act(self, label, fn):
        self.l_action.configure(text=f"{label}…")

        def run():
            out = fn()
            self.after(0, lambda: self.l_action.configure(text=f"{label}: done {out or ''}"[:120]))
        threading.Thread(target=run, daemon=True).start()

    def _restart_server(self):
        active = (self.state.get("local") or {}).get("active", 0)
        if active and not messagebox.askyesno("Restart server", f"{active} request(s) are being read right now and "
                                              "will be cut off. Restart anyway?", icon="warning", parent=self):
            return
        self._act("Restart server", lambda: "pid " + (kill_matching("apps.openai_speech") or "none").replace("\n", ","))

    def _restart_tunnel(self):
        self._act("Restart tunnel", lambda: "pid " + (kill_matching("cloudflared.exe.*tunnel") or "none").replace("\n", ","))

    def _start_task(self):
        self._act("Start task", lambda: run_ps(f"Start-ScheduledTask -TaskName '{self.args.task}'"))

    def _stop_all(self):
        if not messagebox.askyesno("Stop all", "Stop the speech server and the tunnel? The public URL goes offline "
                                   "until you press Start task.", icon="warning", parent=self):
            return
        def stop():
            run_ps(f"Stop-ScheduledTask -TaskName '{self.args.task}'")
            kill_matching("vieneu-autostart|serve_public.ps1|apps.openai_speech|cloudflared.exe.*tunnel")
            return "(server + tunnel stopped; Start task to bring them back)"
        self._act("Stop all", stop)


def main():
    ap = argparse.ArgumentParser(description="VieNeu-TTS desktop monitor")
    ap.add_argument("--logs", default=os.environ.get("VIENEU_LOG_DIR", "logs"), help="directory of the log files")
    ap.add_argument("--local-url", default=os.environ.get("VIENEU_LOCAL_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--public-url", default=os.environ.get("VIENEU_PUBLIC_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--task", default=os.environ.get("VIENEU_TASK_NAME", "VieNeu-TTS"), help="scheduled task name")
    ap.add_argument("--api-key", default=None, help="server API key (default: VIENEU_API_KEY or the repo's .env)")
    args = ap.parse_args()
    args.public_url = args.public_url.rstrip("/")
    args.local_url = args.local_url.rstrip("/")
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # crisp text on HiDPI screens
    except Exception:
        pass
    Monitor(args).mainloop()


if __name__ == "__main__":
    main()
