"""apps/monitor_desktop.py: the incremental log reader and the log-line parsers
(no window is opened)."""
import sys
import time

import pytest

pytest.importorskip("tkinter")

from apps.monitor_desktop import ACCESS_RE, DONE_RE, GpuStats, LogTail, is_polling, log_level, parse_done
from apps.monitor_ui import bucket_max, median, nice_max, overall


def test_logtail_returns_each_complete_line_once(tmp_path):
    p = tmp_path / "server.err.log"
    p.write_bytes(b"one\ntw")
    t = LogTail(str(p))
    assert t.read_new() == "one\n"            # "tw" is still being written
    assert t.read_new() == ""
    with open(p, "ab") as f:
        f.write(b"o\nthree\n")
    assert t.read_new() == "two\nthree\n"
    assert t.read_new() == ""


def test_logtail_follows_a_recreated_file(tmp_path):
    p = tmp_path / "w.log"
    p.write_bytes(b"old line that is long\n")
    t = LogTail(str(p))
    assert t.read_new() == "old line that is long\n"
    p.write_bytes(b"new\n")                    # truncated / recreated by a restart
    assert t.read_new() == "new\n"


def test_logtail_missing_file_is_empty(tmp_path):
    assert LogTail(str(tmp_path / "nope.log")).read_new() == ""


def test_logtail_starts_a_big_file_at_a_whole_line(tmp_path, monkeypatch):
    monkeypatch.setattr("apps.monitor_desktop.LOG_TAIL_BYTES", 10)
    p = tmp_path / "big.log"
    p.write_bytes(b"first line\nsecond\nlast\n")
    assert LogTail(str(p)).read_new() == "last\n"


def test_done_line_keeps_its_own_time_and_gives_speed():
    line = "2026-10-02 08:28:35,030 INFO vieneu.api: spk-1 done: ttfa=404ms total=1.83s audio=2.96s rtf=%s active=2"
    t, ttfa, speed = parse_done(line % "0.50")
    assert time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) == "2026-10-02 08:28:35"
    assert (ttfa, speed) == (404.0, 2.0)
    assert parse_done(line % "0.00")[2] is None            # not generated here: no speed
    assert parse_done(line.replace("404ms", "-") % "None")[1:] == (None, None)
    assert parse_done("INFO keep-warm: 0.33s") is None


def test_polling_and_levels():
    line = 'INFO:     127.0.0.1:1 - "GET %s HTTP/1.1" %s OK'
    assert is_polling(line % ("/debug/activity", 200)) and is_polling(line % ("/health", 200))
    assert not is_polling(line % ("/v1/voices", 200))
    assert log_level(line % ("/v1/voices", 200)) == ""
    assert log_level(line % ("/v1/voices", 429)) == "warn" and log_level(line % ("/v1/voices", 500)) == "err"
    assert log_level("2026-12-29T18:32:59Z WRN Connection terminated") == "warn"


def test_chart_helpers():
    pts = [(t, 9 if t == 50 else 1) for t in range(100)]
    out = bucket_max(pts, 0, 100, 10)
    assert len(out) == 10 and max(v for _, v in out) == 9  # the one-sample peak survives
    assert bucket_max([(0, None), (1, None)] * 5, 0, 10, 2) == [(0, None)]
    assert [nice_max(v) for v in (0, 0.3, 2.1, 640, 1111)] == [1.0, 0.4, 4, 1000, 2000]
    assert median([3, None, 1]) == 2 and median([None]) is None


def test_overall_names_the_first_thing_that_is_wrong():
    st = {"local": {"status": "ok", "waiting": 0}, "public": {"status": "ok"}, "tunnel_proc": True, "task": "Running"}
    assert overall({})[0] == "muted" and overall(st)[0] == "ok"
    assert overall({**st, "local": None})[1] == "The speech server is down"
    assert "tunnel" in overall({**st, "tunnel_proc": False, "public": None})[1]
    assert overall({**st, "task": "Ready"})[0] == "warn"


def test_parsers_match_real_server_lines():
    done = ("2026-10-02 08:28:35,030 INFO vieneu.api: spk-40ba8e1d done: ttfa=404ms total=1.83s "
            "audio=2.96s rtf=0.62 active=2")
    m = DONE_RE.search(done)
    assert m and m.group(1) == "404ms" and m.group(2) == "0.62"
    m = ACCESS_RE.search('INFO:     127.0.0.1:57083 - "POST /v1/audio/speech HTTP/1.1" 200 OK')
    assert m and m.groups() == ("POST", "/v1/audio/speech", "200")
    assert ACCESS_RE.search('INFO:     115.72.48.131:0 - "GET /health HTTP/1.1" 200 OK').group(2) == "/health"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows performance counters")
def test_gpu_sample_is_none_or_complete():
    g = GpuStats().sample([0])
    assert g is None or (set(g) == {"name", "util", "engine", "used", "total", "proc"}
                         and 0 <= g["util"] <= 100 and g["proc"] == 0)


def _rec(rid, state, env_n, segment=0):
    return {"id": rid, "state": state, "voice": "Mai Anh", "text": "Xin chào các bạn.", "client": "1.2.3.4",
            "via": "cloudflare", "country": "VN", "agent": "python-httpx/0.27", "format": "wav", "rate": 48000,
            "t_start": 0.0, "t_slot": 0.0, "ttfa": 300, "audio_s": env_n / 20, "segments": ["xin chào", "các bạn"],
            "segment": segment, "env": [0.1] * min(env_n, 200), "env_n": env_n, "t_end": None, "error": None}


def test_live_view_follows_a_request_to_recent():
    tk = pytest.importorskip("tkinter")
    from apps.monitor_desktop import COLORS
    from apps.monitor_live import LiveView
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        c = tk.Canvas(root, width=1300, height=800)
        c.winfo_width, c.winfo_height = lambda: 1300, lambda: 800      # the hidden window is never laid out
        v = LiveView(c, COLORS, "tts.example.com")
        eng = {"max_streams": 6, "backbone": "llama.cpp", "backbone_gpu": True, "acoustic": "int8"}
        v.eleven = {"on": True, "error": None, "characters": 39, "limit": 40000}
        lines = {"voices": ["Bà Thơm"], "lines": 2, "sent": 1, "chars": 9, "done": 0}
        v.update({"live": [dict(_rec("spk-1", "elevenlabs", 0, -1), eleven=lines)], "recent": [], "engine": eng})
        v.frame(0.05)
        assert any("reading 0 of 1 lines" == c.itemcget(i, "text") for i in c.find_all() if c.type(i) == "text")
        v.update({"live": [_rec("spk-1", "streaming", 30)], "recent": [], "engine": eng})
        v.update({"live": [_rec("spk-1", "streaming", 250, segment=1)], "recent": [], "engine": eng})
        s = v.streams["spk-1"]
        assert len(s["env"]) == 230 and s["seg"] == 1      # 30 known + the 200 newest of the 220 new points
        for _ in range(40):
            assert v.frame(0.05)                           # something is moving
        assert any(p["kind"] == "text" for p in v.particles)
        assert any(p["kind"] == "audio" for p in v.particles)
        done = dict(_rec("spk-1", "done", 250), purpose={"title": "Chương một"}, t_end=1.0, env=[0.1] * 64)
        v.update({"live": [], "recent": [done], "engine": eng})
        for _ in range(30):
            v.frame(0.05)
        assert "spk-1" not in v.streams and c.find_withtag("recent")
        assert any("Chương một" in c.itemcget(i, "text") for i in c.find_withtag("recent") if c.type(i) == "text")
    finally:
        root.destroy()


def test_purpose_says_what_a_request_is_for():
    from apps.monitor_live import purpose
    names = {"w-1": "Trăng Non"}.get
    rec = {"source": "story-services/drain",
           "purpose": {"world": "w-1", "chapter": "c-1", "title": "Chương một", "part": 3, "of": 80}}
    assert purpose(rec, names) == ("Trăng Non › Chương một", "sentence 3/80", "made ahead, nobody waiting")
    rec["purpose"] = {"world": "abcdefgh-9", "chapter": "12345678-9"}      # names not known (yet)
    assert purpose(rec, names)[0] == "world abcdefgh › chapter 12345678"
    rec["purpose"] = {"chapter": "broadcast:b_2026-12-30_sang", "world": "w-1", "part": 1, "of": 9}
    assert purpose(rec, names)[:2] == ("Radio session 2026-12-30 sang", "sentence 1/9")
    assert purpose({"source": "", "agent": "curl/8"}) == ("", "", "")           # an older server, another client


def test_elevenlabs_budget_and_requests_in_words():
    from apps.monitor_eleven import request_row
    from apps.monitor_live import eleven_budget, eleven_note
    d = {"on": True, "error": None, "characters": 39, "limit": 40000}
    assert eleven_budget(d) == ("ok", "39 of 40,000 characters")
    assert [eleven_budget({**d, "characters": n})[0] for n in (32000, 40000)] == ["warn", "bad"]
    assert eleven_budget({**d, "error": "x"})[0] == "bad"
    assert eleven_budget({"on": False}) == ("muted", "off") and eleven_budget(None)[0] == "muted"
    e = {"voices": ["Bà Thơm"], "lines": 2, "sent": 1, "chars": 1200, "done": 2}
    r = {"state": "done", "error": None, "t_end": 0.0, "text": "Ai  đấy?", "purpose": {}, "source": "", "eleven": e}
    assert eleven_note(r) == "ElevenLabs 2 lines, 1,200 characters" and eleven_note({"eleven": None}) == ""
    free = {**r, "eleven": {**e, "lines": 1, "sent": 0, "chars": 0}}
    assert eleven_note(free) == "ElevenLabs 1 line, already on disk"
    assert request_row(r)[1:] == ("Ai đấy?", "Bà Thơm", "2", "1,200", "done")
    assert request_row(free)[4:] == ("0, saved", "done")
    assert request_row({**free, "state": "error", "error": "only 3 left"})[4:] == ("0", "only 3 left")


def test_world_names_are_asked_once_in_the_background():
    from apps.monitor_audio import WorldNames
    asked = []

    def fetch(url):
        asked.append(url)
        return (200, {"name": "Trăng  Non"}) if url.startswith("https://b/") else (404, None)

    def wait(names, wid):
        end = time.time() + 5
        while names.get(wid) is None and time.time() < end:
            time.sleep(0.01)
        return names.get(wid)

    names = WorldNames(fetch, ("https://a", "https://b"))
    assert wait(names, "w-1") == "Trăng Non" and names.get("w-1") == "Trăng Non"
    assert asked == ["https://a/api/worlds/w-1", "https://b/api/worlds/w-1"]
    assert names.get("../admin?x=") == "" and len(asked) == 2                # never into a URL
    assert wait(WorldNames(lambda url: (403, None), ("https://a",)), "w-2") == ""   # private: no name to show
