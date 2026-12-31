"""ElevenLabs lines inside a VieNeu request, against a stand-in for their API:
who may use them, what is billed, what is kept, and what a failure costs."""
import io
import json

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from apps import openai_speech as api
from test_openai_speech import FakeTTS
from vieneu_utils import elevenlabs as el

PUBLIC = {"Authorization": "Bearer public"}
STUDIO = {**PUBLIC, "X-VieNeu-Studio": "studio"}
BA = "Bà Thơm-emotions"


def _mp3(seconds=1.0, rate=44100):
    t = np.arange(int(seconds * rate)) / rate
    b = io.BytesIO()
    sf.write(b, 0.5 * np.sin(2 * np.pi * 220 * t).astype(np.float32), rate, format="MP3")
    return b.getvalue()


@pytest.fixture
def remote():
    class Remote:
        sent, answer = [], None

        def __call__(self, request):
            self.sent.append((request, json.loads(request.content)))
            return self.answer(request) if self.answer else httpx.Response(200, content=_mp3())
    r = Remote()
    r.sent = []
    return r


@pytest.fixture
def client(monkeypatch, tmp_path, remote):
    voices = tmp_path / "voices.json"
    voices.write_text(json.dumps({BA: "abcdefgh1234", "Ông Tư-emotions": {"voice_id": "zyxwvuts9876", "stability": 0.3}}),
                      encoding="utf-8")
    for k, v in {"VIENEU_API_KEY": "public", "VIENEU_STUDIO_KEY": "studio", "ELEVENLABS_API_KEY": "secret",
                 "VIENEU_ELEVENLABS_VOICES": str(voices), "VIENEU_ELEVENLABS_DIR": str(tmp_path / "cache"),
                 "VIENEU_ELEVENLABS_MONTHLY_CHARS": "50", "VIENEU_VOICES_DIR": "0"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(api, "Vieneu", lambda **kw: FakeTTS())
    monkeypatch.setattr(el.time, "sleep", lambda s: None)
    e = api.Engine()
    e.eleven._http = httpx.Client(transport=httpx.MockTransport(remote))
    monkeypatch.setattr(api, "ENGINE", e)
    with TestClient(api.app) as c:
        yield c


def _say(client, text, headers=STUDIO, **body):
    return client.post("/v1/audio/speech", json={"input": text, "response_format": "pcm", **body}, headers=headers)


def _used(client):
    return client.get("/v1/elevenlabs/usage", headers=STUDIO).json()["characters"]


def test_one_request_joins_both_engines(client, remote):
    r = _say(client, f"[voice=Mai Anh] Mở cửa. [voice={BA}] [thở dài] Vào đây. [reset] Hết.")
    assert r.status_code == 200 and r.headers["X-VieNeu-ElevenLabs-Parts"] == "1"
    assert api.ENGINE.tts.texts[-2:] == [" Mở cửa. ", " Hết."]        # VieNeu's own lines only
    (req, body), = remote.sent
    assert body == {"text": "[sighs] Vào đây.", "model_id": "eleven_v4", "language_code": "vi"}
    assert req.url.path.endswith("/abcdefgh1234") and req.headers["xi-api-key"] == "secret"
    seconds = len(r.content) / 2 / 48000
    assert 0.2 + 1.2 < seconds < 0.2 + 1.5                            # two 0.1 s lines around the 1 s clip
    assert api.ENGINE.active == 0


def test_only_the_studio_header_reaches_them(client, remote):
    for body in ({"input": "Chào.", "voice": BA}, {"input": f"[voice={BA}] Chào."}):
        r = client.post("/v1/audio/speech", json=body, headers=PUBLIC)
        assert r.status_code == 400 and "unknown voice" in r.json()["error"]["message"]
    assert client.get("/v1/elevenlabs/usage", headers=PUBLIC).status_code == 404
    names = [v["id"] for v in client.get("/v1/voices", headers=PUBLIC).json()["data"]]
    assert BA not in names and "Mai Anh" in names
    assert BA in [v["id"] for v in client.get("/v1/voices", headers=STUDIO).json()["data"]]
    assert _say(client, "Chào.", {**PUBLIC, "X-VieNeu-Studio": "guess"}, voice=BA).status_code == 401
    assert _say(client, "Chào.", {"X-VieNeu-Studio": "studio"}, voice=BA).status_code == 401   # not instead of the API key
    assert _say(client, "Chào.", PUBLIC).status_code == 200
    assert remote.sent == []


def test_a_line_is_paid_for_once(client, remote):
    a = _say(client, "Vào đây.", voice=BA)
    b = _say(client, f"[voice={BA}] Vào đây. [reset]")
    assert a.content == b.content and len(remote.sent) == 1 and _used(client) == 8
    _say(client, f"[voice={BA}] Ai? [voice=Mai Anh] Tôi. [voice={BA}] Ai?")     # twice in one request
    assert len(remote.sent) == 2 and _used(client) == 11


def test_over_the_limit_sends_nothing(client, remote):
    r = _say(client, f"[voice={BA}] Ngắn. [voice=Ông Tư-emotions] " + "dài " * 15)
    assert r.status_code == 402 and "left" in r.json()["error"]["message"]
    assert remote.sent == [] and _used(client) == 0


def test_unreadable_usage_file_stops_spending(client, remote):
    (api.ENGINE.eleven.folder / "usage.json").write_text("{broken")
    assert _say(client, "Chào.", voice=BA).status_code == 503
    assert remote.sent == []


def test_a_refusal_is_not_counted_and_leaks_no_key(client, remote):
    remote.answer = lambda r: httpx.Response(401, json={"detail": {"message": "quota exceeded"}})
    r = _say(client, "Chào.", voice=BA)
    assert r.status_code == 502 and "quota exceeded" in r.json()["error"]["message"] and "secret" not in r.text
    assert _used(client) == 0 and api.ENGINE.active == 0
    remote.answer = None
    assert _say(client, "Chào.", voice=BA).status_code == 200


@pytest.mark.parametrize("answer", [
    lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow")),       # may have been billed
    lambda r: httpx.Response(200, content=b"<html>"),                 # billed, not audio
])
def test_lost_audio_stays_counted_and_is_not_kept(client, remote, answer):
    remote.answer = answer
    assert _say(client, "Chào.", voice=BA).status_code == 502
    assert _used(client) == 5
    remote.answer = None
    assert _say(client, "Chào.", voice=BA).status_code == 200


def test_busy_remote_is_asked_again(client, remote):
    remote.answer = lambda r: httpx.Response(429) if len(remote.sent) < 3 else httpx.Response(200, content=_mp3())
    assert _say(client, "Chào.", voice="Ông Tư-emotions").status_code == 200
    assert len(remote.sent) == 3 and remote.sent[-1][1]["voice_settings"] == {"stability": 0.3}
    assert _used(client) == 5


def test_speed_and_volume_apply(client):
    plain = _say(client, "Chào.", voice=BA).content
    fast = _say(client, "Chào.", voice=BA, speed=2.0, volume=0.5).content
    assert len(fast) == pytest.approx(len(plain) / 2, rel=0.1)
    peak = [np.abs(np.frombuffer(x, "<i2").astype(int)).max() for x in (plain, fast)]
    assert peak[1] == pytest.approx(peak[0] / 2, rel=0.15)


def test_the_monitor_sees_budget_voices_and_requests(client, monkeypatch, remote):
    monkeypatch.setattr(api, "LOOPBACK", (*api.LOOPBACK, "testclient"))
    monkeypatch.setattr(api, "ACTIVITY", api.Activity())
    seen = []
    remote.answer = lambda r: (seen.append(api.ACTIVITY.snapshot()["live"][0]), httpx.Response(200, content=_mp3()))[1]
    _say(client, f"[voice={BA}] Ai? [voice=Mai Anh] Tôi. [voice={BA}] Ai?")
    assert seen[0]["state"] == "elevenlabs" and seen[0]["eleven"]["lines"] == 2
    _say(client, "Chào.", PUBLIC)                                      # no ElevenLabs in it: not listed
    _say(client, "x" * 60, voice=BA)                                   # over the limit
    d = client.get("/debug/elevenlabs", headers=PUBLIC).json()
    assert (d["characters"], d["limit"], d["saved_lines"], d["model"]) == (3, 50, 1, "eleven_v4")
    assert [v["name"] for v in d["voices"]] == [BA, "Ông Tư-emotions"] and "abcdefgh1234" not in str(d)
    refused, spoken = d["requests"]
    assert spoken["eleven"] == {"voices": [BA], "lines": 2, "sent": 1, "chars": 3, "done": 1}
    assert spoken["state"] == "done" and refused["state"] == "error" and "left" in refused["error"]
    assert client.get("/debug/elevenlabs", headers={**PUBLIC, "cf-ray": "1"}).status_code == 404
    assert client.get("/debug/elevenlabs").status_code == 401
    (api.ENGINE.eleven.folder / "usage.json").write_text("{broken")
    assert "cannot read" in client.get("/debug/elevenlabs", headers=PUBLIC).json()["error"]
    monkeypatch.setattr(api.ENGINE, "eleven", None)
    assert client.get("/debug/elevenlabs", headers=PUBLIC).json() == {"on": False}


def test_asking_while_they_are_off_is_an_error(client, monkeypatch):
    monkeypatch.setattr(api.ENGINE, "eleven", None)
    assert _say(client, "Chào.").status_code == 503


def test_their_names_cannot_be_enrolled(client):
    r = client.post("/v1/voices", data={"name": BA}, files={"file": ("a.wav", b"RIFF", "audio/wav")}, headers=PUBLIC)
    assert r.status_code == 409


def test_levels_meet_but_whispers_stay_quieter():
    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    level = [20 * np.log10(np.sqrt((el.fit(a * tone, 48000, 48000)[12000:36000] ** 2).mean())) for a in (0.3, 0.1, 0.01)]
    assert level[0] == pytest.approx(-18, abs=0.5) and level[1] == pytest.approx(-18, abs=0.5)
    assert level[2] < -30


@pytest.mark.parametrize("env", [{"VIENEU_STUDIO_KEY": ""}, {"VIENEU_STUDIO_KEY": "public"},
                                 {"VIENEU_ELEVENLABS_VOICES": "/nowhere.json"}, {"ELEVENLABS_API_KEY": ""}])
def test_incomplete_settings_turn_it_off(client, monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert el.ElevenLabs.from_env() is None
