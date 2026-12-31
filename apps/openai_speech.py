"""
VieNeu-TTS — OpenAI-compatible speech API (streaming), CPU or GPU.
==================================================================
Drop-in for ``POST /v1/audio/speech``: any OpenAI SDK / Pipecat / LiveKit /
Vercel AI client works by changing ``base_url``. Audio streams as it is
generated — the first bytes leave ~115 ms after the request on an RTX 3060,
~600 ms on a 6-core CPU (see docs/streaming.vi.md for every number).

    uv run python -m apps.openai_speech                 # http://127.0.0.1:8000
    VIENEU_BACKEND=onnx uv run python -m apps.openai_speech   # force CPU

    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
    with client.audio.speech.with_streaming_response.create(
        model="vieneu-v3-turbo", voice="Mai Anh", input="Xin chào! Đây là chế độ streaming của VieNeu, phát tới đâu nghe tới đó.",
        response_format="pcm",              # 48 kHz s16le mono (see `sample_rate` below)
    ) as r:
        for chunk in r.iter_bytes(4096):
            play(chunk)

Request body (OpenAI fields + a few extras, all optional but ``input``):
    model            any string; reported back as-is
    input            text, chunked internally at ``max_chars`` (256)
    voice            preset name (GET /v1/voices) or one added with POST /v1/voices
    response_format  "pcm" (s16le, no header) | "wav" (header with unknown length,
                     plays as it streams). mp3/opus/aac/flac → 400.
    stream_format    "audio" (default: raw chunked body) | "sse" (Server-Sent
                     Events: {"type":"speech.audio.delta","audio":"<base64>"} ...
                     {"type":"speech.audio.done","usage":{...}})
    speed            0.25-4 (OpenAI's range; cleanest 0.7-1.5)
    pitch            extra: semitones, -12..12 (0 = the voice as is)
    volume           extra: output gain 0.1-4 (soft-limited above 1)
    effort           extra: 0-2, vocal strain: 1 raised voice, 2 shouting
                     Speed, pitch and effort are spoken by the model itself: the
                     voice's reference is reshaped (memoised, kept on disk; ~1.3 s CPU to build)
                     and only a small rest is DSP. VIENEU_PROSODY=dsp: all DSP.
                     All can change mid-text with inline tags, from the tag on:
                     "[speed=1.3]", "[pitch=-2 speed=0.9]", "[effort=2 volume=1.5]",
                     "[voice=Mai Anh]",
                     "[reset]" (back to the request's values). Non-verbal cues
                     "[cười]" "[thở dài]" "[hắng giọng]" are spoken as before.
                     See src/vieneu_utils/prosody.py.
    instructions     accepted for compatibility, ignored (header X-VieNeu-Ignored):
                     tone/emotion come from the voice — clone one from a sample
                     spoken in that mood (POST /v1/voices) and switch with [voice=…]
    sample_rate      48000 (native) | 24000 (OpenAI's pcm rate) | 16000 | 8000 —
                     resampled on the fly (soxr), per chunk, no extra latency
    temperature, top_k, top_p, repetition_penalty, max_chars   sampling extras,
                     range-checked (out of range → 400): 0-2 / 1-1024 / (0, 1] / 1-2 / 64-512

A request with ``X-VieNeu-No-Wait: 1`` is not queued: with no free stream slot it
gets 429 at once (story-services asks for the next sentence ahead this way).

``X-VieNeu-Source: story-services/drain`` names who asks and why, and ``X-VieNeu-For:
world=<id>&chapter=<id>&title=<text>&part=12&of=80`` (URL-encoded, every field optional)
what the speech is for. Both are only shown in the desktop monitor.

POST /v1/voices refuses (409) the name of a built-in voice or alias, so a client
cannot swap out a voice other clients rely on (e.g. the default one).

Concurrency: GPU serves ``VIENEU_MAX_STREAMS`` streams at once (continuous
batching, default 16); CPU serves one (fp32) or two (int8) — the ONNX engine
interleaves them frame by frame but they share the cores.
Extra requests wait up to ``VIENEU_QUEUE_TIMEOUT`` s in a queue of at most
``VIENEU_QUEUE`` entries, then get 429 with Retry-After.
Run ahead (CPU / llama.cpp): a long input is spoken chunk by chunk; while one
plays, its next chunks are generated on stream slots nobody uses, up to
``VIENEU_RUN_AHEAD`` extra (default MAX_STREAMS-1, 0 = off). One slot stays free
for the next request, and a queued request takes a lent slot back at once.
Merging: a request for exactly the same speech (input, voice, sampling extras,
sample_rate) as one still running — or still queued — reads that one's audio
instead of generating its own: no slot of its own, and both callers get the
same audio (header ``X-VieNeu-Merged-Into: <request id>``). It can join while
the audio so far is under ``VIENEU_MERGE_WINDOW`` s (default 30). Off with
``VIENEU_MERGE=0``, or per request with ``X-VieNeu-No-Merge: 1`` (a fresh take).

Environment:
    VIENEU_BACKEND=auto|onnx|pytorch   VIENEU_DEVICE=auto|cuda|cpu
    VIENEU_PRECISION=fp32|int8 (CPU)   VIENEU_ONNX_DIR=... (local ONNX export)
    VIENEU_MAX_STREAMS=16 (GPU)        VIENEU_QUEUE=16   VIENEU_QUEUE_TIMEOUT=10
    VIENEU_RUN_AHEAD=MAX_STREAMS-1 (spare slots one request may borrow; 0 = off)
    VIENEU_THREADS=0 (ONNX intra-op threads; 0 = engine default)
    VIENEU_LLAMACPP_LIB=<llama.cpp release dir>  backbone on llama.cpp — Vulkan on
                        any GPU (AMD/Intel/NVIDIA) or ggml CPU, streams batched;
                        VIENEU_LLAMACPP_NGL=99 (0 = CPU)  VIENEU_LLAMACPP_TYPE=q8_0
                        VIENEU_LLAMACPP_SEQS=16  VIENEU_LLAMACPP_GGUF=... (docs/llamacpp.md)
                        VIENEU_ACOUSTIC_BATCHED=1  VIENEU_ACOUSTIC_QUANT=int8|fp32
                        VIENEU_ACOUSTIC_THREADS=0 (0 = cores/4, max 4)
    VIENEU_API_KEY=...  (Bearer auth; unset = open — logged as a warning when
                        HOST is not a loopback address)
    VIENEU_CORS_ORIGINS=https://nhatphucpham.github.io  web pages allowed to call the
                        API from a browser (comma-separated origins; 0 = none).
                        They still need the API key
    VIENEU_KEEP_WARM_SECONDS=0  after this many idle seconds, speak a short line
                        (in no caller's slot) so the OS does not page the model out;
                        0 = off. VIENEU_PIN_MB=0  Windows: keep this many MB of the
                        process resident (hard minimum working set); 0 = off
    VIENEU_STALL_TIMEOUT=60  a request that waits this many seconds for its next
                        audio means the engine hangs (a native call that never
                        returns cannot be interrupted): /health turns 503, every
                        thread's stack goes to VIENEU_STALL_DIR (~/.cache/vieneu/stalls)
                        and the process exits for its supervisor to restart; 0 = off
    VIENEU_PROSODY=native|dsp  how speed/pitch/effort are made (see `speed` above)
    VIENEU_PREWARM="effort=1;effort=2;speed=1.2;speed=0.85;pitch=2;pitch=-2"  settings
                        whose voice variants are built in the background while
                        idle, for VIENEU_PREWARM_VOICES=a,b (default: every voice);
                        0 = off. They are kept in VIENEU_VARIANT_DIR
                        (~/.cache/vieneu/variants; 0 = memory only) across restarts
    ELEVENLABS_API_KEY=...  VIENEU_STUDIO_KEY=...  ElevenLabs voices in the same
                        request, for the owner's own videos: only a request with
                        the header X-VieNeu-Studio: <VIENEU_STUDIO_KEY>, next to
                        the usual Bearer key, sees or uses them. Names and
                        ids in VIENEU_ELEVENLABS_VOICES (elevenlabs_voices.json);
                        VIENEU_ELEVENLABS_MONTHLY_CHARS=40000 (docs/elevenlabs.vi.md)
    VIENEU_WATERMARK=1                 HOST=127.0.0.1  PORT=8000
                                       (HOST=0.0.0.0 to serve other machines; the
                                       Docker profiles set it)
"""
from __future__ import annotations

import base64
import collections
import faulthandler
import hmac
import io
import itertools
import json
import logging
import os
import re
import struct
import threading
import time
import urllib.parse
import uuid
import wave
import weakref
from typing import Any, Iterator, Optional

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from vieneu import Vieneu
from vieneu_utils.vi_prosody import VOICE_REVISION
from vieneu_utils.elevenlabs import ElevenLabs, ElevenLabsError, Line, nfc, spoken_text
from vieneu_utils.custom_voices import custom_voices_dir, load_custom_voices, save_custom_voice
from vieneu_utils.prosody import (Leveler, Part, Prosody, ProsodyError, Shifter, apply_gain,
                                   clauses, plan_for, split_prosody)

CLAUSE_GAP_S = 0.12   # pause between the clauses of a shout, each generated on its own

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("vieneu.api")

SAMPLE_RATE = 48_000
MODEL_ID = "vieneu-v3-turbo"
RATES = (48_000, 24_000, 16_000, 8_000)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# ── engine + admission ───────────────────────────────────────────────────────

class Engine:
    """The model plus the admission gate (how many streams run at once)."""

    def __init__(self):
        backend = os.environ.get("VIENEU_BACKEND", "auto")
        device = os.environ.get("VIENEU_DEVICE", "auto")
        kw: dict = dict(backend=backend, device=device,
                        precision=os.environ.get("VIENEU_PRECISION", "fp32"),
                        onnx_dir=os.environ.get("VIENEU_ONNX_DIR") or None,
                        threads=_env_int("VIENEU_THREADS", 0),
                        max_streams=_env_int("VIENEU_MAX_STREAMS", 16))
        log.info("⏳ loading VieNeu-TTS v3 Turbo (backend=%s device=%s)", backend, device)
        t = time.perf_counter()
        self.tts = Vieneu(mode="v3turbo", **kw)
        self.backend = self.tts.backend
        # The voices and aliases that exist before any client enrolls one;
        # POST /v1/voices may not replace them.
        self.builtin_voices = frozenset(self.tts._preset_voices) | frozenset(self.tts._voice_aliases)
        # Voices enrolled through POST /v1/voices in an earlier run (voices_custom/).
        self._custom_dir = custom_voices_dir()
        for vname, preset in load_custom_voices(self._custom_dir):
            if vname in self.builtin_voices:
                log.warning("saved voice '%s' clashes with a built-in voice; not loaded", vname)
                continue
            self.tts._preset_voices[vname] = preset
            if not self.tts._default_voice:
                self.tts._default_voice = vname
        if self._custom_dir is not None:
            log.info("custom voices: %s (%d loaded)", self._custom_dir,
                     sum(1 for n in self.tts._preset_voices if n not in self.builtin_voices))
        self.watermark = os.environ.get("VIENEU_WATERMARK", "1") != "0"
        self.eleven = ElevenLabs.from_env()      # None = off
        # GPU: the scheduler batches every stream. CPU: the ONNX engine interleaves
        # calls frame by frame, but they share the cores — measured on a 6-core
        # desktop, fp32 keeps one stream real-time (RTF 0.58; two → 1.19), int8
        # two (RTF 0.35; two → 0.67). With the llama.cpp backbone
        # (VIENEU_LLAMACPP_LIB) all streams step together through one frame
        # scheduler — six stay real-time on a Ryzen 5 3600 + RX 590, four with the
        # per-stream acoustic head (docs/llamacpp.md).
        # VIENEU_MAX_STREAMS overrides any of these.
        self.sched = self.tts._get_stream_scheduler() if self.backend == "pytorch" else None
        lite = getattr(self.tts, "engine", None)
        lite_sched, batcher = getattr(lite, "sched", None), getattr(lite, "batcher", None)
        self._lite_runner = lite_sched or batcher
        self._exiting = False
        self.stall: Optional[BaseException] = None   # set by _stall_loop
        if self.sched is not None:
            self.max_streams = self.sched.B
        else:
            cpu_default = 2 if kw["precision"] == "int8" else 1
            if lite_sched is not None:
                cpu_default = min(6, lite_sched.bb.n_seq_max)
            elif batcher is not None:
                cpu_default = min(4, batcher.bb.n_seq_max)
            self.max_streams = _env_int("VIENEU_MAX_STREAMS", cpu_default) if "VIENEU_MAX_STREAMS" in os.environ else cpu_default
        self.max_queue = _env_int("VIENEU_QUEUE", self.max_streams)
        self.queue_timeout = float(os.environ.get("VIENEU_QUEUE_TIMEOUT", "10"))
        # Run ahead: a request may speak its next text chunks on slots nobody
        # uses, up to this many at once (0 = one chunk after another). One slot
        # always stays free for the next request, and none is lent while one waits.
        self.run_ahead = max(0, _env_int("VIENEU_RUN_AHEAD", self.max_streams - 1))
        self._gate = threading.BoundedSemaphore(self.max_streams)
        self._lock = threading.Lock()
        self.active = 0
        self.waiting = 0
        self.lent = 0
        # Warm-up: capture the CUDA graphs / load the ONNX graphs before the
        # first client pays for it.
        self.speak_short()
        self.last_used = time.monotonic()
        log.info("✅ ready in %.1fs: backend=%s max_streams=%d queue=%d", time.perf_counter() - t,
                 self.backend, self.max_streams, self.max_queue)

    def acquire(self, wait: bool = True) -> None:
        """Take a stream slot, queuing up to `queue_timeout` s; 429 when none comes.
        `wait=False` (header ``X-VieNeu-No-Wait: 1``) answers 429 at once instead:
        for a caller asking ahead, who would rather ask again later than queue."""
        with self._lock:
            if self.waiting >= self.max_queue:
                raise HTTPException(429, "server busy: queue full", headers={"Retry-After": "1"})
            self.waiting += 1
        try:
            if not (self._gate.acquire(timeout=self.queue_timeout) if wait else self._gate.acquire(blocking=False)):
                raise HTTPException(429, "server busy: timed out waiting for a stream slot",
                                    headers={"Retry-After": "2"})
        finally:
            with self._lock:
                self.waiting -= 1
        with self._lock:
            self.active += 1

    def release(self) -> None:
        with self._lock:
            self.active -= 1
            self.last_used = time.monotonic()
        self._gate.release()

    def lend(self) -> bool:
        """A spare slot for run-ahead, or False: never the last free one, never
        while a request waits for a slot."""
        with self._lock:
            if self.waiting or self.max_streams - self.active - self.lent < 2:
                return False
            if not self._gate.acquire(blocking=False):
                return False
            self.lent += 1
            return True

    def give_back(self) -> None:
        with self._lock:
            self.lent -= 1
        self._gate.release()

    def speak_short(self) -> None:
        for _ in self.tts.infer_stream("Xin chào.", apply_watermark=False):
            pass

    def keep_warm(self) -> bool:
        """Speak a short line when no stream runs, so every weight is touched again.

        On a machine short of RAM the OS pages an idle model out: the first request
        after ~15 idle minutes waited 6 s for its first byte instead of 0.25 s. Takes
        a slot only if one is free right now, and is not counted as a request."""
        if self.active or not self._gate.acquire(blocking=False):
            return False
        try:
            self.speak_short()
        finally:
            self._gate.release()
        with self._lock:
            self.last_used = time.monotonic()
        return True

    def stream_error(self) -> Optional[BaseException]:
        """Why the GPU stream scheduler (or the llama.cpp backbone) died, or the
        engine hangs; else None. None of these recovers: every request is refused
        until the process restarts."""
        if self.stall is not None:
            return self.stall
        if self.sched is not None:
            return getattr(self.sched, "error", None)
        bb = getattr(self._lite_runner, "bb", None)
        return getattr(bb, "fault", None)

    def exit_if_broken(self) -> None:
        """A dead engine only answers 503, so exit and let the supervisor (the
        watchdog, a container restart policy) bring up a fresh process.
        VIENEU_EXIT_ON_FAULT=0 keeps the process up, refusing requests."""
        err = self.stream_error()
        if err is None or os.environ.get("VIENEU_EXIT_ON_FAULT", "1") == "0":
            return
        with self._lock:
            if self._exiting:
                return
            self._exiting = True
        log.critical("💥 speech engine is down (%r); exiting in 2 s so the supervisor restarts it", err)
        # os._exit: a graceful shutdown could block on the crashed native backend.
        threading.Timer(2.0, os._exit, (70,)).start()

    def voices(self) -> list:
        out = []
        for name, v in self.tts._preset_voices.items():
            out.append({"id": name, "name": name, "description": v.get("description", ""),
                        "gender": v.get("gender", ""), "featured": v.get("featured"),
                        "aliases": list(v.get("aliases") or [])})
        return out


class _Lender:
    """What one request may borrow from the ``Engine`` (``vieneu/run_ahead.py``)."""

    def __init__(self, eng: Engine):
        self._eng = eng
        self._lock = threading.Lock()
        self.held = 0

    def borrow(self) -> bool:
        with self._lock:
            if self.held >= self._eng.run_ahead or not self._eng.lend():
                return False
            self.held += 1
            return True

    def give_back(self) -> None:
        with self._lock:
            self.held -= 1
        self._eng.give_back()

    def wanted(self) -> bool:
        return self._eng.waiting > 0


class _Slot:
    """One ``Engine`` stream slot, released exactly once: by the stream's own
    ``finally``, or — when the body is never iterated because the client left
    while queued — when the dropped body is garbage-collected."""

    def __init__(self, eng: Engine):
        self._eng = eng
        self._lock = threading.Lock()
        self._held = True

    def release(self) -> None:
        with self._lock:
            held, self._held = self._held, False
        if held:
            self._eng.release()


def _source(value: Optional[str]) -> str:
    """The caller's own name for why it sent this request (``X-VieNeu-Source``, e.g.
    ``story-services/drain``), so the monitor can tell a cron job from a listener.
    Free text from the client: kept short and printable."""
    return "".join(ch for ch in (value or "") if ch.isprintable())[:40].strip()


def _purpose(value: Optional[str]) -> dict:
    """What the speech is for (``X-VieNeu-For``, URL-encoded so Vietnamese fits a header):
    ``world`` and ``chapter`` ids, a ``title``, and sentence ``part`` ``of`` how many.
    From the client, for the monitor only: known fields, short, never an error."""
    try:
        given = dict(urllib.parse.parse_qsl((value or "")[:1500], max_num_fields=16))
    except ValueError:
        return {}
    out: dict = {}
    for key in ("world", "chapter", "title"):
        text = "".join(ch for ch in given.get(key, "") if ch.isprintable())[:120].strip()
        if text:
            out[key] = text
    for key in ("part", "of"):
        if re.fullmatch(r"[0-9]{1,6}", given.get(key, "")):
            out[key] = int(given[key])
    return out


class Activity:
    """What the server is doing right now, for ``GET /debug/activity`` (the desktop
    monitor draws it): every request from queued to done, which normalized text
    chunk it is speaking, and a loudness envelope of the audio it has produced."""

    ENV_WIN = SAMPLE_RATE // 20          # one envelope point per 50 ms of audio
    ENV_TAIL = 200                       # points sent per live request (10 s)

    def __init__(self, keep: int = 40):
        self._lock = threading.Lock()
        self.live: dict = {}
        self.recent: "collections.deque[dict]" = collections.deque(maxlen=keep)
        self.eleven: "collections.deque[dict]" = collections.deque(maxlen=keep)   # those with ElevenLabs lines
        self.served, self.audio_s = 0, 0.0
        self.started = time.time()

    def start(self, rid: str, req: "SpeechRequest", request: Optional[Request]) -> dict:
        h = request.headers if request is not None else {}
        rec = {"id": rid, "state": "queued", "voice": req.voice or "", "text": req.input[:2000],
               "chars": len(req.input), "format": req.response_format.lower(), "stream": req.stream_format,
               "rate": req.sample_rate,
               "client": h.get("cf-connecting-ip") or (request.client.host if request is not None and request.client else "?"),
               "via": "cloudflare" if "cf-ray" in h else "direct", "country": h.get("cf-ipcountry") or "",
               "agent": (h.get("user-agent") or "")[:80], "source": _source(h.get("x-vieneu-source")),
               "purpose": _purpose(h.get("x-vieneu-for")),
               "t_start": time.time(), "t_slot": None,
               "ttfa": None, "audio_s": 0.0, "segments": [], "segment": -1,
               "env": collections.deque(maxlen=self.ENV_TAIL), "env_n": 0, "_carry": np.zeros(0, np.float32),
               "_busy": None,            # monotonic time it began waiting for its next audio
               "t_end": None, "error": None,
               "eleven": None}           # ElevenLabs' part: voices, lines, sent, chars, done
        with self._lock:
            self.live[rid] = rec
        return rec

    def segment(self, rec: dict, i: int, chunks: list) -> None:
        with self._lock:
            if len(chunks) > len(rec["segments"]):   # later parts of a tagged input add theirs
                rec["segments"] = [c[:400] for c in chunks[:64]]
            rec["segment"] = i

    def audio(self, rec: dict, chunk: np.ndarray) -> None:
        if "_carry" not in rec:          # already finished
            return
        x = np.concatenate([rec["_carry"], np.asarray(chunk, np.float32)])
        n = len(x) // self.ENV_WIN
        rms = np.sqrt(np.mean(x[:n * self.ENV_WIN].reshape(n, self.ENV_WIN) ** 2, axis=1)) if n else ()
        with self._lock:                 # snapshot() copies these from another thread
            rec["env"].extend(round(float(v), 4) for v in rms)
            rec["env_n"] += n
            rec["_carry"] = x[n * self.ENV_WIN:]
            rec["audio_s"] += len(chunk) / SAMPLE_RATE

    def set(self, rec: dict, **kw) -> None:
        with self._lock:
            rec.update(kw)

    def stalled(self, timeout: float, since: float = 0.0) -> Optional[tuple]:
        """(request id, seconds) of the live request that has waited longest for
        its next audio, if over `timeout`. Time before `since` is not counted."""
        now = time.monotonic()
        with self._lock:
            waits = [(now - max(r["_busy"], since), rid) for rid, r in self.live.items()
                     if r["_busy"] is not None]
        s, rid = max(waits, default=(0.0, ""))
        return (rid, s) if s > timeout else None

    def finish(self, rid: str, state: str, error: Optional[str] = None) -> None:
        with self._lock:
            rec = self.live.pop(rid, None)
            if rec is None:
                return
            rec.update(state=state, t_end=time.time(), error=error)
            env = list(rec["env"])
            # The finished request keeps a 64-point outline of its (last 10 s of) audio.
            rec["env"] = [float(max(env[i * len(env) // 64:(i + 1) * len(env) // 64] or [0])) for i in range(64)] \
                if env else []
            rec.pop("_carry", None)
            rec["text"] = rec["text"][:300]
            rec["segments"] = []
            self.recent.appendleft(rec)
            if rec["eleven"]:
                self.eleven.appendleft(rec)
            if state == "done":
                self.served += 1
                self.audio_s += rec["audio_s"]

    def eleven_report(self, rec: dict, **kw) -> None:
        with self._lock:                 # a new dict: snapshot() hands out the old one
            rec["eleven"] = {**(rec["eleven"] or {}), **kw}

    def eleven_requests(self) -> list:
        with self._lock:
            return [{k: r[k] for k in ("id", "t_end", "state", "error", "text", "source", "purpose", "eleven")}
                    for r in self.eleven]

    def snapshot(self) -> dict:
        def pub(r: dict) -> dict:
            return {k: (list(v) if k == "env" else v) for k, v in r.items() if not k.startswith("_")}
        with self._lock:
            live = [pub(r) for r in self.live.values()]
            recent = [pub(r) for r in self.recent]
            served, audio_s = self.served, self.audio_s
        return {"now": time.time(), "started": self.started, "served": served, "audio_s": round(audio_s, 2),
                "live": live, "recent": recent}


ACTIVITY = Activity()
ENGINE: Optional[Engine] = None


def engine() -> Engine:
    global ENGINE
    if ENGINE is None:
        ENGINE = Engine()
    return ENGINE


def _pin_working_set(mb: int) -> None:
    """Windows: keep at least `mb` MB of this process resident.

    A hard minimum working set: the memory manager trims other processes before
    it pages these out. Pages count once touched, so the warm-up and the
    keep-warm line bring the model in. Needs no admin rights (every user holds
    SeIncreaseWorkingSetPrivilege)."""
    if mb <= 0 or os.name != "nt":
        return
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                                               ctypes.c_uint32]
    hard_min, soft_max = 0x1, 0x8  # QUOTA_LIMITS_HARDWS_MIN_ENABLE | ..._MAX_DISABLE
    lo = mb << 20
    if k32.SetProcessWorkingSetSizeEx(k32.GetCurrentProcess(), lo, lo + (512 << 20), hard_min | soft_max):
        log.info("📌 keeping %d MB of the model resident", mb)
    else:
        log.warning("could not pin %d MB resident (error %d)", mb, ctypes.get_last_error())


def _keep_warm_loop(eng: Engine, idle_s: float) -> None:
    while True:
        time.sleep(max(5.0, idle_s / 4))
        if time.monotonic() - eng.last_used < idle_s:
            continue
        try:
            t = time.perf_counter()
            if eng.keep_warm():
                log.info("keep-warm: %.2fs", time.perf_counter() - t)
        except Exception:  # never take the server down over a warm-up line
            log.exception("keep-warm failed")


def _dump_stacks(rid: str) -> Optional[str]:
    """Every thread's Python stack, in a file of its own: the supervisor starts
    the server's log afresh, and the stacks say which call hangs."""
    folder = os.environ.get("VIENEU_STALL_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "vieneu", "stalls")
    path = os.path.join(folder, f"{time.strftime('%Y%m%d-%H%M%S')}-{rid}.txt")
    try:
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            faulthandler.dump_traceback(file=f, all_threads=True)
        return path
    except Exception:  # noqa: BLE001 - the restart matters more than the dump
        log.exception("could not save the stacks")
        return None


def _check_stall(eng: Engine, timeout: float, since: float = 0.0) -> bool:
    """Take the server down if a request has had no audio for `timeout` s."""
    hit = ACTIVITY.stalled(timeout, since)
    if hit is None:
        return False
    rid, waited = hit
    eng.stall = TimeoutError(f"no audio for {waited:.0f}s ({rid})")
    log.critical("⏱️ %s has had no audio for %.0fs: the engine hangs; stacks in %s", rid, waited, _dump_stacks(rid))
    eng.exit_if_broken()
    return True


def _stall_loop(eng: Engine, timeout: float) -> None:
    poll = min(5.0, timeout / 4)
    last, since = time.monotonic(), 0.0
    while True:
        time.sleep(poll)
        now = time.monotonic()
        if now - last > poll + 10:     # the machine slept: that time is nobody's stall
            since = now
        last = now
        if _check_stall(eng, timeout, since):
            return


DEFAULT_PREWARM = "effort=1;effort=2;speed=1.2;speed=0.85;pitch=2;pitch=-2"


def _prewarm_jobs(eng: Engine) -> list:
    """(voice, plan) pairs to build ahead: every setting in ``VIENEU_PREWARM``
    (``;``-separated tag bodies, ``0`` = off) for every voice in
    ``VIENEU_PREWARM_VOICES`` (``,``-separated; default: all built-in voices)."""
    spec = os.environ.get("VIENEU_PREWARM", DEFAULT_PREWARM).strip()
    if spec in ("", "0") or not hasattr(eng.tts, "voice_variant"):
        return []
    names = [v.strip() for v in os.environ.get("VIENEU_PREWARM_VOICES", "").split(",") if v.strip()]
    if not names:
        names = list(getattr(eng.tts, "_preset_voices", {}))
    plans = []
    for body in (b.strip() for b in spec.split(";")):
        if not body:
            continue
        try:
            (part,) = split_prosody(f"[{body}] x")
        except (ProsodyError, ValueError):
            log.warning("prewarm: skipping bad setting %r", body)
            continue
        plan = plan_for(part.prosody, True)
        if plan.reshapes_reference and plan not in plans:
            plans.append(plan)
    return [(v, p) for v in names if eng.tts.resolve_voice_name(v) for p in plans]


def _prewarm_loop(eng: Engine, jobs: list, poll_s: float = 1.0) -> None:
    """Build the voice variants of ``jobs`` one by one, only while no request
    is streaming or waiting, so a listener never shares the CPU with it. A
    variant already on disk loads in milliseconds."""
    t0, built = time.perf_counter(), 0
    for voice, plan in jobs:
        while eng.active or eng.waiting:
            time.sleep(poll_s)
        try:
            t = time.perf_counter()
            eng.tts.voice_variant(voice, plan)
            built += (time.perf_counter() - t) > 0.2          # a real build, not a disk hit
        except Exception:  # never take the server down over a warm-up
            log.exception("prewarm %r failed", voice)
    log.info("prewarm: %d voice variants ready (%d built) in %.0fs", len(jobs), built, time.perf_counter() - t0)


# ── auth / errors in OpenAI's shape ───────────────────────────────────────────

def _auth(authorization: Optional[str] = Header(default=None)) -> None:
    key = os.environ.get("VIENEU_API_KEY")
    if key and not hmac.compare_digest((authorization or "").encode(), f"Bearer {key}".encode()):
        raise HTTPException(401, "invalid api key")


def _eleven_for(eng: Engine, request: Optional[Request]) -> Optional[ElevenLabs]:
    """The ElevenLabs voices, for a request that asks for them with the owner's key in
    ``X-VieNeu-Studio``; None without that header. A wrong key, or voices that are off,
    is an error: the caller meant to use them."""
    given = request.headers.get("x-vieneu-studio") if request is not None else None
    if given is None:
        return None
    key = os.environ.get("VIENEU_STUDIO_KEY")
    if not key or not hmac.compare_digest(given.encode(), key.encode()):
        raise HTTPException(401, "invalid X-VieNeu-Studio key")
    if eng.eleven is None:
        raise HTTPException(503, "ElevenLabs voices are off; see the server's log")
    return eng.eleven


def _error(status: int, message: str, code: Optional[str] = None, headers=None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error",
                                   "code": code or status}}, status_code=status, headers=headers)


# The Falemag film studio, whose users enter their own key.
DEFAULT_CORS_ORIGINS = "https://nhatphucpham.github.io"


def _cors_origins() -> list:
    value = os.environ.get("VIENEU_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).strip()
    if value == "0":
        return []
    return [origin.strip().rstrip("/") for origin in value.split(",") if origin.strip()]


app = FastAPI(title="VieNeu-TTS speech API", version="1.0")
# No credentials: the key travels in a header, never in a cookie.
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins(), allow_methods=["GET", "POST"],
                   allow_headers=["Authorization", "Content-Type", "X-VieNeu-No-Wait", "X-VieNeu-No-Merge",
                                  "X-VieNeu-Studio"],
                   expose_headers=["Retry-After", "X-VieNeu-Merged-Into", "X-VieNeu-ElevenLabs-Parts"], max_age=86400)


@app.exception_handler(HTTPException)
async def _http_exc(_req: Request, exc: HTTPException):
    return _error(exc.status_code, str(exc.detail), headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def _invalid_request(_req: Request, exc: RequestValidationError):
    # Field and reason only: FastAPI's default echoes the rejected value, and a
    # NaN (which json.loads accepts) cannot be encoded back — the 422 became a 500.
    errs = exc.errors()
    first = errs[0] if errs else {}
    field = ".".join(str(p) for p in first.get("loc", ()) if p not in ("body", "query", "header"))
    msg = first.get("msg", "invalid request")
    return _error(400, f"{field}: {msg}" if field else msg)


@app.on_event("startup")
def _startup() -> None:
    eng = engine()
    _pin_working_set(_env_int("VIENEU_PIN_MB", 0))
    idle_s = _env_int("VIENEU_KEEP_WARM_SECONDS", 0)
    if idle_s > 0:
        threading.Thread(target=_keep_warm_loop, args=(eng, idle_s), name="keep-warm", daemon=True).start()
    stall_s = _env_int("VIENEU_STALL_TIMEOUT", 60)
    if stall_s > 0:
        threading.Thread(target=_stall_loop, args=(eng, stall_s), name="stall-watch", daemon=True).start()
    jobs = _prewarm_jobs(eng)
    if jobs:
        threading.Thread(target=_prewarm_loop, args=(eng, jobs), name="prewarm", daemon=True).start()


# ── audio helpers ────────────────────────────────────────────────────────────

def _pcm16(x: np.ndarray) -> bytes:
    return (np.asarray(x, dtype=np.float32) * 32767).clip(-32768, 32767).astype("<i2").tobytes()


def _wav_header(rate: int) -> bytes:
    """A WAV header claiming an unknown (huge) length, so players start at once."""
    h = io.BytesIO()
    with wave.open(h, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.setnframes(0)
    b = bytearray(h.getvalue())
    struct.pack_into("<I", b, 4, 0xFFFFFFFF)      # RIFF size
    struct.pack_into("<I", b, len(b) - 4, 0xFFFFFFFF)   # data size
    return bytes(b)


class _Resampler:
    """48 kHz → ``rate`` chunk by chunk with carried state (soxr), no added latency."""

    def __init__(self, rate: int):
        self.rate = rate
        self._rs = None
        if rate != SAMPLE_RATE:
            import soxr
            self._rs = soxr.ResampleStream(SAMPLE_RATE, rate, 1, dtype="float32", quality="HQ")

    def __call__(self, x: np.ndarray, last: bool = False) -> np.ndarray:
        if self._rs is None:
            return x
        return self._rs.resample_chunk(np.asarray(x, dtype=np.float32), last=last)


# ── /v1/audio/speech ─────────────────────────────────────────────────────────

class SpeechRequest(BaseModel):
    model: str = MODEL_ID
    input: str = Field(min_length=1, max_length=20_000)
    voice: Optional[str] = None
    response_format: str = "wav"
    stream_format: str = "audio"
    speed: Optional[float] = Field(None, ge=0.25, le=4.0, allow_inf_nan=False)
    pitch: float = Field(0.0, ge=-12.0, le=12.0, allow_inf_nan=False)   # semitones
    volume: float = Field(1.0, ge=0.1, le=4.0, allow_inf_nan=False)     # output gain
    effort: float = Field(0.0, ge=0.0, le=2.0, allow_inf_nan=False)     # 1 raised, 2 shouting
    instructions: Optional[str] = None
    sample_rate: int = SAMPLE_RATE
    # Bounded so one request cannot break the GPU scheduler every stream shares:
    # e.g. a huge top_k overflowed its int64 slot and NaN reached multinomial.
    # 0.5 reads more words right than 0.8: +2 points over 72 sentences, in four runs (2026-11).
    temperature: float = Field(0.5, ge=0.0, le=2.0, allow_inf_nan=False)
    top_k: int = Field(25, ge=1, le=1024)   # 1024 = the codec's vocabulary
    top_p: float = Field(0.95, gt=0.0, le=1.0, allow_inf_nan=False)
    repetition_penalty: float = Field(1.2, ge=1.0, le=2.0, allow_inf_nan=False)
    max_chars: int = Field(256, ge=64, le=512)


def _prosody_parts(req: SpeechRequest):
    """The input cut at its prosody tags (raises ProsodyError on a bad value)."""
    base = Prosody(req.speed or 1.0, req.pitch, req.voice or None, req.volume, req.effort)
    return split_prosody(req.input, base) or [Part(req.input, base)]


def _eleven_clips(eleven: ElevenLabs, req: SpeechRequest, rec: dict) -> dict:
    """{part index: 48 kHz audio} for the parts ElevenLabs speaks. Speed, pitch and
    volume are made here (its v4 model has no such settings); effort is a [shouting] tag."""
    lines = {i: Line(v, spoken_text(p.text, p.prosody.effort)) for i, p in enumerate(_prosody_parts(req))
             if (v := eleven.voice(p.prosody.voice)) is not None}
    if not lines:
        return {}
    ACTIVITY.set(rec, state="elevenlabs")
    ACTIVITY.eleven_report(rec, voices=list(dict.fromkeys(x.voice.name for x in lines.values())),
                           lines=len(lines), sent=0, chars=0, done=0)
    clips = eleven.speak(list(lines.values()), SAMPLE_RATE, lambda **kw: ACTIVITY.eleven_report(rec, **kw))
    ACTIVITY.set(rec, state="queued")
    return dict(zip(lines, clips))


def _shaped_stream(eng: Engine, req: SpeechRequest, rec: Optional[dict],
                   clips: Optional[dict] = None) -> Iterator[np.ndarray]:
    """48 kHz chunks for ``req``: each part of the input spoken in its own voice,
    speed, pitch, volume and effort. Natively (default) the voice's reference is
    reshaped so the model speaks that way itself and only the small rest is DSP
    (see vieneu_utils/prosody.py); ``VIENEU_PROSODY=dsp`` does it all as DSP.
    With effort each clause is its own generation and a leveler holds the
    loudness, so a shout stays loud to the end.
    Plain text with none of them set is one untouched call. ``clips`` holds the
    parts ElevenLabs has already spoken."""
    parts = _prosody_parts(req)
    native = os.environ.get("VIENEU_PROSODY", "native") != "dsp" and hasattr(eng.tts, "voice_variant")
    seen: list = []                                  # text chunks of earlier calls, for the monitor
    for i, part in enumerate(parts):
        p = part.prosody
        if clips and i in clips:
            shift = Shifter(p.speed, p.pitch, SAMPLE_RATE)
            y = clips[i] if shift.identity else np.concatenate(
                [shift(clips[i]), shift(np.zeros(0, np.float32), last=True)])
            yield apply_gain(y, p.volume)
            continue
        plan = plan_for(p, native)
        voice = p.voice
        if plan.reshapes_reference:
            voice = eng.tts.voice_variant(p.voice, plan)   # memoised + on disk; ~1.3 s CPU to build
        shift = Shifter(plan.res_speed, plan.res_pitch, SAMPLE_RATE)
        level = Leveler(plan.level_db, SAMPLE_RATE) if plan.level_db is not None else None
        post = not shift.identity or plan.gain != 1.0 or level is not None
        texts = clauses(part.text) if plan.by_clause else [part.text]
        gap = np.zeros(int(CLAUSE_GAP_S * SAMPLE_RATE), np.float32)

        def raw() -> Iterator[np.ndarray]:
            """The model's audio for this part, clause after clause."""
            for k, text in enumerate(texts):
                mine: list = []

                def on_seg(i, chunks, base=len(seen), mine=mine):
                    mine[:] = chunks
                    ACTIVITY.segment(rec, base + i, seen + list(chunks))
                gen = eng.tts.infer_stream(
                    text, voice=voice, apply_watermark=eng.watermark and not post,
                    temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                    repetition_penalty=req.repetition_penalty, max_chars=req.max_chars,
                    on_segment=on_seg if rec else None,
                    lender=_Lender(eng) if eng.run_ahead else None,
                )
                try:
                    if k:
                        yield gap
                    yield from gen
                finally:
                    getattr(gen, "close", lambda: None)()   # a caller that left frees the stream now
                seen.extend(mine)

        if not post:
            yield from raw()
            continue
        end = object()
        for chunk in itertools.chain(raw(), (end,)):
            last = chunk is end
            if not last and (chunk is None or len(chunk) == 0):
                continue
            y = shift(np.zeros(0, np.float32) if last else chunk, last=last)
            if level is not None:
                y = level(y, last=last)
            y = apply_gain(y, plan.gain)
            if len(y):
                yield eng.tts._apply_watermark(y) if eng.watermark else y


def _speech_chunks(eng: Engine, req: SpeechRequest, rid: str, slot: _Slot,
                   rec: Optional[dict] = None, clips: Optional[dict] = None) -> Iterator[np.ndarray]:
    """float32 chunks at ``req.sample_rate``; logs TTFA / RTF; holds one stream slot."""
    t0 = time.perf_counter()
    first = None
    emitted = 0
    rs = _Resampler(req.sample_rate)
    state, error = "cancelled", None             # unless the loop runs to the end

    def busy(on: bool) -> None:
        """Waiting for the engine, or (off) for the client to take the audio."""
        if rec:
            ACTIVITY.set(rec, _busy=time.monotonic() if on else None)
    busy(True)
    try:
        for chunk in _shaped_stream(eng, req, rec, clips):
            busy(True)
            if chunk is None or len(chunk) == 0:
                continue
            if first is None:
                first = time.perf_counter() - t0
                if rec:
                    ACTIVITY.set(rec, state="streaming", ttfa=round(first * 1000))
            emitted += len(chunk)
            if rec:
                ACTIVITY.audio(rec, chunk)
            out = rs(chunk)
            if len(out):
                busy(False)
                yield out
                busy(True)
        tail = rs(np.zeros(0, np.float32), last=True)
        if len(tail):
            busy(False)
            yield tail
        state = "done"
    except Exception as e:  # noqa: BLE001 - recorded for the monitor, then re-raised
        state, error = "error", repr(e)[:200]
        eng.exit_if_broken()
        raise
    finally:
        ACTIVITY.finish(rid, state, error)
        slot.release()
        total = time.perf_counter() - t0
        audio_s = emitted / SAMPLE_RATE
        log.info("%s done: ttfa=%s total=%.2fs audio=%.2fs rtf=%s active=%d", rid,
                 f"{first*1000:.0f}ms" if first is not None else "-", total, audio_s,
                 f"{total/audio_s:.2f}" if audio_s else "-", eng.active)


def _leader_source(eng: Engine, req: SpeechRequest, rid: str, rec: dict, wait: bool,
                   eleven: Optional[ElevenLabs] = None) -> Iterator[np.ndarray]:
    """Take a stream slot (429 if none comes), then speak ``req``. Lazy: the slot
    is taken on the first pull, so a request merged into this one while it is
    still queued waits with it instead of queuing for a slot of its own.
    ElevenLabs' lines come first: waiting for them holds no slot and is not
    mistaken for a hanging engine, and a refusal is still a real error status."""
    clips = None
    if eleven is not None:
        try:
            clips = _eleven_clips(eleven, req, rec)
        except ElevenLabsError as e:
            ACTIVITY.finish(rid, "error", str(e)[:200])
            raise HTTPException(e.status, str(e)) from None
        except Exception as e:  # noqa: BLE001 - recorded for the monitor, then re-raised
            ACTIVITY.finish(rid, "error", repr(e)[:200])
            raise
    try:
        eng.acquire(wait=wait)
    except HTTPException:
        ACTIVITY.finish(rid, "rejected", "server busy (429)")
        raise
    ACTIVITY.set(rec, state="prefill", t_slot=time.time())
    yield from _speech_chunks(eng, req, rid, _Slot(eng), rec, clips)


class _Broadcast:
    """One generation, read by every request that asked for exactly the same
    speech while it runs. Whichever reader needs the next chunk first pulls it
    from the source (one at a time); the others read it from the buffer. The
    source is closed — its stream slot freed — when the last reader leaves.

    New readers may join while the audio so far is under ``window`` samples;
    after that the buffer keeps only what some reader has yet to send."""

    def __init__(self, source: Iterator[np.ndarray], key: tuple, rid: str, merges: "_Merges", window: int):
        self.source, self.key, self.rid = source, key, rid
        self._merges, self._window = merges, window
        self._lock = threading.Lock()        # buffer and readers
        self._pull = threading.Lock()        # one reader at a time runs the source
        self._chunks: list = []
        self._base = 0                       # index of _chunks[0] in the whole stream
        self._samples = 0
        self._done, self._err = False, None
        self._pos: dict = {}                 # reader id -> index of its next chunk
        self._ids = itertools.count()
        self.joinable, self.closed = True, False

    def subscribe(self) -> Optional[Iterator[np.ndarray]]:
        with self._lock:
            if not self.joinable or self.closed:
                return None
            sid = next(self._ids)
            self._pos[sid] = self._base
        it = self._read(sid)
        # A reader that is never iterated never runs its finally.
        weakref.finalize(it, self._leave, sid)
        return it

    def readers(self) -> int:
        with self._lock:
            return len(self._pos)

    def _read(self, sid: int) -> Iterator[np.ndarray]:
        try:
            while True:
                with self._lock:
                    i = self._pos[sid]
                    if i - self._base < len(self._chunks):
                        chunk = self._chunks[i - self._base]
                        self._pos[sid] = i + 1
                        if not self.joinable:
                            self._trim()
                    elif self._done:
                        if self._err is not None:
                            raise self._err
                        return
                    else:
                        chunk = None
                if chunk is not None:
                    yield chunk
                    continue
                with self._pull:
                    with self._lock:
                        if self._done or self._pos[sid] - self._base < len(self._chunks):
                            continue         # another reader pulled it meanwhile
                    err = None
                    try:
                        chunk = next(self.source)
                    except StopIteration:
                        pass
                    except Exception as e:  # noqa: BLE001 - every reader re-raises it
                        err = e
                    with self._lock:
                        if chunk is None:
                            self._done, self._err, self.joinable = True, err, False
                        else:
                            self._chunks.append(chunk)
                            self._samples += len(chunk)
                            if self._samples > self._window:
                                self.joinable = False
                    if chunk is None:
                        self._merges.drop(self)
        finally:
            self._leave(sid)

    def _trim(self) -> None:
        low = min(self._pos.values())
        if low > self._base:
            del self._chunks[:low - self._base]
            self._base = low

    def _leave(self, sid: int) -> None:
        with self._lock:
            if self._pos.pop(sid, None) is None:
                return
            if self._pos:
                return
            self.closed = True
            abandon = not self._done
        self._merges.drop(self)
        if abandon:
            with self._pull:
                self.source.close()          # the stream's finally frees its slot
            ACTIVITY.finish(self.rid, "cancelled")   # no-op unless it never started


class _Merges:
    """Generations running now, by what they speak. A request for exactly the
    same speech (text, voice, sampling, rate) as one already running reads that
    one's audio instead of generating its own: no second slot, no second wait
    in the queue, and the same audio for both callers."""

    def __init__(self):
        self._lock = threading.Lock()
        self.live: dict = {}

    def join_or_lead(self, key: tuple, make_source, rid: str, window: int):
        """(rid of the request that generates, reader iterator)."""
        with self._lock:
            b = self.live.get(key)
            it = b.subscribe() if b is not None else None
            if it is not None:
                return b.rid, it
            b = _Broadcast(make_source(), key, rid, self, window)
            self.live[key] = b
            return rid, b.subscribe()

    def drop(self, b: _Broadcast) -> None:
        with self._lock:
            if self.live.get(b.key) is b:
                del self.live[b.key]


MERGES = _Merges()


def _merge_key(eng: Engine, req: SpeechRequest) -> tuple:
    voice = (eng.tts.resolve_voice_name(req.voice) or req.voice) if req.voice else None   # or an ElevenLabs one
    return (req.input, voice, req.temperature, req.top_k, req.top_p, req.repetition_penalty,
            req.max_chars, req.sample_rate, req.speed or 1.0, req.pitch, req.volume, req.effort)


def _merged_chunks(it: Iterator[np.ndarray], rid: str, rec: dict, rate: int) -> Iterator[np.ndarray]:
    """A merged request's audio, read from the one it joined; recorded for the
    monitor, which keeps it in state "merged" (it holds no stream slot)."""
    t0, n = time.perf_counter(), 0
    state, error = "cancelled", None
    try:
        for c in it:
            if n == 0:
                ACTIVITY.set(rec, ttfa=round((time.perf_counter() - t0) * 1000))
            n += len(c)
            yield c
        state = "done"
    except HTTPException:
        state, error = "rejected", "server busy (429)"
        raise
    except Exception as e:  # noqa: BLE001 - recorded for the monitor, then re-raised
        state, error = "error", repr(e)[:200]
        raise
    finally:
        ACTIVITY.set(rec, audio_s=n / rate)
        ACTIVITY.finish(rid, state, error)


def _audio_body(chunks: Iterator[np.ndarray], fmt: str, rate: int) -> Iterator[bytes]:
    if fmt == "wav":
        yield _wav_header(rate)
    for c in chunks:
        yield _pcm16(c)


def _sse_body(chunks: Iterator[np.ndarray], fmt: str, rate: int) -> Iterator[bytes]:
    def ev(obj: dict) -> bytes:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
    n = 0
    if fmt == "wav":
        yield ev({"type": "speech.audio.delta", "audio": base64.b64encode(_wav_header(rate)).decode()})
    for c in chunks:
        n += len(c)
        yield ev({"type": "speech.audio.delta", "audio": base64.b64encode(_pcm16(c)).decode()})
    yield ev({"type": "speech.audio.done",
              "usage": {"output_samples": n, "sample_rate": rate, "seconds": round(n / rate, 3)}})


@app.post("/v1/audio/speech", dependencies=[Depends(_auth)])
def speech(req: SpeechRequest, request: Request = None):
    eng = engine()
    fmt = req.response_format.lower()
    if fmt not in ("pcm", "wav"):
        raise HTTPException(400, f"response_format '{fmt}' not supported; use 'pcm' or 'wav'")
    if req.stream_format not in ("audio", "sse"):
        raise HTTPException(400, "stream_format must be 'audio' or 'sse'")
    if req.sample_rate not in RATES:
        raise HTTPException(400, f"sample_rate must be one of {RATES}")
    eleven = _eleven_for(eng, request)

    def known(name: str) -> bool:
        return eng.tts.resolve_voice_name(name) is not None or (eleven is not None and eleven.voice(name) is not None)
    if req.voice and not known(req.voice):
        raise HTTPException(400, f"unknown voice '{req.voice}'; see GET /v1/voices")
    try:
        parts = _prosody_parts(req)
    except ProsodyError as e:
        raise HTTPException(400, str(e)) from None
    for part in parts:
        v = part.prosody.voice
        if v and not known(v):
            raise HTTPException(400, f"unknown voice '{v}' in [voice=…]; see GET /v1/voices")
    if eng.stream_error() is not None:
        # Say so now: once the 200 headers are out, a failure only truncates the body.
        raise HTTPException(503, "speech engine is down; it is restarting (see /health)")
    rid = f"spk-{uuid.uuid4().hex[:8]}"
    rec = ACTIVITY.start(rid, req, request)
    h = request.headers if request is not None else {}
    # 429 if the server is full (taken on the first pull); released when the stream ends
    wait = h.get("x-vieneu-no-wait") != "1"
    leader = rid
    if os.environ.get("VIENEU_MERGE", "1") != "0" and h.get("x-vieneu-no-merge") != "1":
        window = int(float(os.environ.get("VIENEU_MERGE_WINDOW", "30")) * req.sample_rate)
        leader, it = MERGES.join_or_lead(_merge_key(eng, req),
                                         lambda: _leader_source(eng, req, rid, rec, wait, eleven), rid, window)
        if leader == rid:
            # Its record follows the generation, which outlives this caller when
            # others merged into it: closed by the stream, or by _Broadcast._leave.
            chunks = it
        else:
            log.info("%s merged into %s (same speech)", rid, leader)
            ACTIVITY.set(rec, state="merged", merged=leader)
            chunks = _merged_chunks(it, rid, rec, req.sample_rate)
            weakref.finalize(chunks, ACTIVITY.finish, rid, "cancelled")   # no-op once it finished
    else:
        chunks = _leader_source(eng, req, rid, rec, wait, eleven)
        weakref.finalize(chunks, ACTIVITY.finish, rid, "cancelled")   # no-op once the stream finished
    # Wait for the first audio before sending headers: a request that fails
    # before producing any (a crashed backbone, a bad voice file, a full server)
    # gets a real error status instead of an empty 200.
    try:
        head = next(chunks, None)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - logged by the engine; mapped to a status here
        if eng.stream_error() is not None:
            raise HTTPException(503, "speech engine is down; it is restarting") from e
        raise HTTPException(500, f"speech generation failed: {type(e).__name__}") from e
    body = chunks if head is None else itertools.chain((head,), chunks)
    headers = {"X-Request-Id": rid, "X-Sample-Rate": str(req.sample_rate), "Cache-Control": "no-store"}
    if leader != rid:
        headers["X-VieNeu-Merged-Into"] = leader
    if eleven is not None:
        headers["X-VieNeu-ElevenLabs-Parts"] = str(sum(eleven.voice(p.prosody.voice) is not None for p in parts))
    ignored = [k for k in ("instructions",) if getattr(req, k) is not None]
    if ignored:
        headers["X-VieNeu-Ignored"] = ",".join(ignored)
    if req.stream_format == "sse":
        return StreamingResponse(_sse_body(body, fmt, req.sample_rate),
                                 media_type="text/event-stream", headers=headers)
    media = "audio/wav" if fmt == "wav" else "audio/pcm"
    return StreamingResponse(_audio_body(body, fmt, req.sample_rate), media_type=media, headers=headers)


# ── discovery ────────────────────────────────────────────────────────────────

@app.get("/v1/models", dependencies=[Depends(_auth)])
def models():
    eng = engine()
    return {"object": "list", "data": [{
        "id": MODEL_ID, "object": "model", "created": 0, "owned_by": "vieneu",
        "sample_rate": SAMPLE_RATE, "backend": eng.backend,
        "max_streams": eng.max_streams, "response_formats": ["pcm", "wav"],
        "stream_formats": ["audio", "sse"], "sample_rates": list(RATES),
    }]}


@app.get("/v1/voices", dependencies=[Depends(_auth)])
def voices(request: Request):
    eng = engine()
    data = eng.voices()
    eleven = _eleven_for(eng, request)
    if eleven is not None:
        data += [{"id": v.name, "name": v.name, "description": v.description, "gender": v.gender,
                  "featured": None, "aliases": [], "provider": "elevenlabs"} for v in eleven.voices.values()]
    return {"object": "list", "data": data}


@app.get("/v1/elevenlabs/usage", dependencies=[Depends(_auth)])
def elevenlabs_usage(request: Request):
    """Characters sent to ElevenLabs this month, for the owner only."""
    eleven = _eleven_for(engine(), request)
    if eleven is None:
        raise HTTPException(404, "Not Found")
    try:
        return eleven.usage()
    except ElevenLabsError as e:
        raise HTTPException(e.status, str(e)) from None


# A voice name is a label: letters/digits (any script), spaces, dots, dashes,
# underscores; 1-64 chars, no control characters. It ends up in logs and in the
# voices file, so anything else is rejected at the boundary.
_VOICE_NAME = re.compile(r"[^\W_][\w .\-]{0,63}")
_CLIP_EXTS = {".wav": ".wav", ".mp3": ".mp3", ".flac": ".flac", ".ogg": ".ogg", ".m4a": ".m4a"}
_MAX_CLIP_BYTES = 20 * 1024 * 1024


@app.post("/v1/voices", dependencies=[Depends(_auth)])
def add_voice(name: str = Form(...), file: UploadFile = File(...), denoise: bool = Form(True),
              description: str = Form("")):
    """Enroll a 3-8 s reference clip as ``voice=name`` (in memory, for this process).

    Plain ``def``: FastAPI runs it in a thread, so the blocking upload read,
    temp file and enrolment do not stall the event loop.
    """
    import tempfile
    eng = engine()
    if not _VOICE_NAME.fullmatch(name):
        raise HTTPException(400, "voice name: 1-64 letters, digits, spaces, '.', '-' or '_'")
    if not _VOICE_NAME.fullmatch(description or "x"):
        raise HTTPException(400, "description: 1-64 letters, digits, spaces, '.', '-' or '_'")
    if name in eng.builtin_voices:
        # add_voice would replace it for every client, including the default voice.
        raise HTTPException(409, f"'{name}' is a built-in voice; choose another name")
    if eng.eleven is not None and eng.eleven.voice(nfc(name)) is not None:
        raise HTTPException(409, f"'{name}' is reserved; choose another name")
    # The suffix only picks the decoder; it is mapped to a constant, never taken from the client.
    ext = _CLIP_EXTS.get(os.path.splitext(file.filename or "")[1].lower(), ".wav")
    data = file.file.read(_MAX_CLIP_BYTES + 1)
    if len(data) > _MAX_CLIP_BYTES:
        raise HTTPException(413, "reference clip larger than 20 MB")
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        eng.tts.add_voice(name, path, denoise=denoise, description=description)
    except HTTPException:
        raise
    except Exception as e:   # noqa: BLE001
        raise HTTPException(400, f"could not enroll voice: {e}")
    finally:
        os.unlink(path)
    if eng._custom_dir is not None:
        try:
            save_custom_voice(eng._custom_dir, name, eng.tts._preset_voices[name])
        except Exception as e:   # noqa: BLE001
            # The voice works now; it just will not survive a restart.
            log.warning("could not save voice '%s' to %s: %s", name, eng._custom_dir, e)
    return {"id": name, "name": name, "description": description}


LOOPBACK = ("127.0.0.1", "::1")


def _this_machine(request: Request) -> None:
    """For a monitor on this machine only. Anything that came through a proxy or
    tunnel (cloudflared runs on loopback too) is refused."""
    proxied = any(k in request.headers for k in ("cf-connecting-ip", "cf-ray", "x-forwarded-for"))
    if proxied or not request.client or request.client.host not in LOOPBACK:
        raise HTTPException(404, "Not Found")


@app.get("/debug/elevenlabs", dependencies=[Depends(_auth), Depends(_this_machine)])
def debug_elevenlabs():
    """The ElevenLabs budget, voices and latest requests, for the monitor."""
    eng = engine()
    if eng.eleven is None:
        return {"on": False}
    return {"on": True, **eng.eleven.overview(), "requests": ACTIVITY.eleven_requests()}


@app.get("/debug/activity", dependencies=[Depends(_auth), Depends(_this_machine)])
def debug_activity():
    """Live requests (with their text) for the monitor."""
    eng = engine()
    body = ACTIVITY.snapshot()
    body["engine"] = {
        "backend": eng.backend, "max_streams": eng.max_streams, "active": eng.active, "waiting": eng.waiting,
        "backbone": "llama.cpp" if os.environ.get("VIENEU_LLAMACPP_LIB") else eng.backend,
        "backbone_gpu": bool(os.environ.get("VIENEU_LLAMACPP_LIB"))
        and os.environ.get("VIENEU_LLAMACPP_NGL", "99") != "0" or eng.backend == "pytorch",
        "acoustic": os.environ.get("VIENEU_ACOUSTIC_QUANT", "int8")
        if os.environ.get("VIENEU_ACOUSTIC_BATCHED", "1") != "0" else "per-stream",
        "precision": os.environ.get("VIENEU_PRECISION", "fp32"), "watermark": eng.watermark,
    }
    return body


@app.get("/health")
def health():
    eng = engine()
    body = {"status": "ok", "backend": eng.backend, "max_streams": eng.max_streams,
            "active": eng.active, "waiting": eng.waiting, "lent": eng.lent, "sample_rate": SAMPLE_RATE,
            "voice_revision": VOICE_REVISION}
    err = eng.stream_error()
    if err is not None:
        # 503 so a container healthcheck restarts us: the scheduler does not recover.
        return JSONResponse({**body, "status": "error", "error": f"stream scheduler is down: {err!r}"},
                            status_code=503)
    return body


def main() -> None:
    # Loopback unless told otherwise: the API is open when VIENEU_API_KEY is unset.
    host = os.environ.get("HOST", "127.0.0.1")
    port = _env_int("PORT", 8000)
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("VIENEU_API_KEY"):
        log.warning("⚠️ listening on %s:%d without VIENEU_API_KEY: anyone who can reach this port "
                    "can use the API and enroll voices", host, port)
    # One worker: the model (and on GPU the scheduler) is process-local.
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
