"""Voices spoken by ElevenLabs inside a VieNeu request (apps/openai_speech.py).

A text may switch between VieNeu voices and ElevenLabs voices with ``[voice=…]``;
the ElevenLabs lines are fetched here, before the model starts, and laid into the
same audio. They are for the owner's own videos, not for every caller of the API:
ElevenLabs' plans up to Pro do not allow serving its speech to other end users, so
the server offers these voices only to requests carrying ``VIENEU_STUDIO_KEY`` in ``X-VieNeu-Studio``.
Their audio is never enrolled as a VieNeu voice or used as training data.

Every line is kept on disk by what it says and how, so rendering a video again costs
nothing, and the characters sent are counted per month against a hard limit that is
checked before anything is sent.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger("vieneu.elevenlabs")

API = "https://api.elevenlabs.io/v1/text-to-speech/"
OUTPUT_FORMAT = "mp3_44100_128"      # best format every plan may use
DEFAULT_MODEL = "eleven_v4"          # speaks Vietnamese and follows [whispers]-style tags
DEFAULT_MONTHLY_CHARS = 40_000       # the Starter plan's monthly credits, at 1 credit a character (2026-12)
MAX_LINE_CHARS = 5_000
PARALLEL = 3                         # requests at once the Starter plan allows
TARGET_DB = -18.0                    # speech level of VieNeu's own voices (measured -17 to -18.6)
MAX_LEVEL_DB = 6.0                   # so a whispered line stays quieter than a shouted one
EDGE_PAUSE_S = 0.15

# VieNeu's own cues, in the words ElevenLabs understands. Any other bracketed text
# ([whispers], [sad]…) is passed on as it is.
_CUES = {"cười": "laughs", "thở dài": "sighs", "hắng giọng": "clears throat"}
_CUE_RE = re.compile(r"\[\s*(" + "|".join(_CUES) + r")\s*\]", re.IGNORECASE)


class ElevenLabsError(RuntimeError):
    """``status`` is the HTTP status the API answers with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def nfc(name: str) -> str:
    return unicodedata.normalize("NFC", name).strip()


@dataclass(frozen=True)
class Voice:
    name: str
    voice_id: str
    description: str = ""
    gender: str = ""
    stability: Optional[float] = None


@dataclass(frozen=True)
class Line:
    voice: Voice
    text: str


def load_voices(path: Path) -> Dict[str, Voice]:
    """``{"Thảo Vy-emotions": "<voice_id>", …}``; the value may also be an object with
    ``voice_id``, ``description``, ``gender`` and ``stability``."""
    out: Dict[str, Voice] = {}
    for name, v in json.loads(path.read_text(encoding="utf-8-sig")).items():
        v = {"voice_id": v} if isinstance(v, str) else v
        voice_id = str(v.get("voice_id") or "")
        if not re.fullmatch(r"[A-Za-z0-9]{8,64}", voice_id):
            raise ValueError(f"voice '{name}' has no valid voice_id")
        out[nfc(name)] = Voice(nfc(name), voice_id, v.get("description", ""), v.get("gender", ""),
                               v.get("stability"))
    return out


def spoken_text(text: str, effort: float = 0.0) -> str:
    """What is sent (and billed) for one part of the input."""
    text = _CUE_RE.sub(lambda m: f"[{_CUES[m.group(1).lower()]}]", nfc(text))
    text = re.sub(r"\s+", " ", text)
    return f"[shouting] {text}" if effort >= 1 else text


def fit(wav: np.ndarray, rate: int, out_rate: int) -> np.ndarray:
    """A clip ready to sit between VieNeu's lines: mono, ``out_rate``, silence at the
    ends cut to a short pause, level brought near VieNeu's."""
    x = np.asarray(wav, np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != out_rate:
        import soxr
        x = soxr.resample(x, rate, out_rate, quality="HQ").astype(np.float32)
    hop = out_rate // 100
    n = len(x) // hop
    pause = np.zeros(int(EDGE_PAUSE_S * out_rate), np.float32)
    if n == 0:
        return pause
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    loud = np.flatnonzero(rms > max(1e-4, 0.02 * rms.max()))
    if not len(loud):
        return pause
    x = x[max(0, loud[0] - 2) * hop:(loud[-1] + 6) * hop]
    speech = rms[rms > 0.1 * rms.max()]
    db = 20 * np.log10(np.sqrt((speech ** 2).mean()))
    gain = 10 ** (float(np.clip(TARGET_DB - db, -MAX_LEVEL_DB, MAX_LEVEL_DB)) / 20)
    x = x * np.float32(min(gain, 0.98 / float(np.abs(x).max())))
    return np.concatenate([pause, x, pause])


class ElevenLabs:
    def __init__(self, api_key: str, voices: Dict[str, Voice], folder: Path,
                 model: str = DEFAULT_MODEL, monthly_chars: int = DEFAULT_MONTHLY_CHARS, client=None):
        import httpx
        self._key, self.voices, self.folder = api_key, voices, folder
        self.model, self.monthly_chars = model, monthly_chars
        self._http = client or httpx.Client(timeout=httpx.Timeout(120, connect=10))
        self._pool = ThreadPoolExecutor(PARALLEL, thread_name_prefix="elevenlabs")
        self._lock = threading.Lock()            # the ledger and _running
        self._running: Dict[str, Future] = {}
        folder.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> Optional["ElevenLabs"]:
        """None unless every setting it needs is there."""
        key, studio = os.environ.get("ELEVENLABS_API_KEY"), os.environ.get("VIENEU_STUDIO_KEY")
        if not key:
            return None
        if not studio or studio == os.environ.get("VIENEU_API_KEY"):
            log.warning("ElevenLabs voices are off: set VIENEU_STUDIO_KEY, different from VIENEU_API_KEY")
            return None
        path = Path(os.environ.get("VIENEU_ELEVENLABS_VOICES")
                    or Path(__file__).resolve().parents[2] / "elevenlabs_voices.json")
        try:
            voices = load_voices(path)
            limit = int(os.environ.get("VIENEU_ELEVENLABS_MONTHLY_CHARS") or DEFAULT_MONTHLY_CHARS)
            folder = Path(os.environ.get("VIENEU_ELEVENLABS_DIR")
                          or Path.home() / ".cache" / "vieneu" / "elevenlabs")
            self = cls(key, voices, folder, os.environ.get("VIENEU_ELEVENLABS_MODEL") or DEFAULT_MODEL, limit)
        except Exception as e:  # noqa: BLE001 - VieNeu's own voices must still start
            log.warning("ElevenLabs voices are off: %s: %s", type(e).__name__, e)
            return None
        log.info("ElevenLabs voices: %s (%s, %d characters a month)", ", ".join(voices), self.model, limit)
        return self

    def voice(self, name: Optional[str]) -> Optional[Voice]:
        return self.voices.get(nfc(name)) if name else None

    # ── the month's characters ───────────────────────────────────────────────

    def _ledger(self) -> dict:
        """{"2026-12": 1234, …}. An unreadable file stops spending rather than
        starting again from zero."""
        path = self.folder / "usage.json"
        if not path.exists():
            return {}
        try:
            return {str(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
        except (ValueError, AttributeError, TypeError, OSError) as e:
            raise ElevenLabsError(503, f"cannot read the ElevenLabs usage file {path}: {e}") from None

    def _add(self, month: str, chars: int) -> None:
        used = self._ledger()
        used[month] = max(0, used.get(month, 0) + chars)
        self._write(self.folder / "usage.json", json.dumps(used).encode())

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def usage(self) -> dict:
        month = time.strftime("%Y-%m")
        with self._lock:
            return {"month": month, "characters": self._ledger().get(month, 0), "limit": self.monthly_chars}

    def overview(self) -> dict:
        """What the monitor shows: the budget, the voices (no ids) and what is kept on disk."""
        out: dict = {"model": self.model, "month": time.strftime("%Y-%m"), "limit": self.monthly_chars,
                     "voices": [{"name": v.name, "gender": v.gender, "description": v.description}
                                for v in self.voices.values()], "months": {}, "error": None}
        try:
            with self._lock:
                out["months"] = self._ledger()
        except ElevenLabsError as e:
            out["error"] = str(e)
        out["characters"] = out["months"].get(out["month"], 0)
        sizes = [f.stat().st_size for f in os.scandir(self.folder) if f.name.endswith(".mp3")]
        return {**out, "saved_lines": len(sizes), "saved_bytes": sum(sizes)}

    # ── speech ───────────────────────────────────────────────────────────────

    def _file(self, line: Line) -> Path:
        what = json.dumps([line.voice.voice_id, self.model, line.voice.stability, OUTPUT_FORMAT, line.text])
        return self.folder / (hashlib.sha256(what.encode()).hexdigest()[:40] + ".mp3")

    def speak(self, lines: Sequence[Line], out_rate: int,
              report: Callable[..., None] = lambda **kw: None) -> List[np.ndarray]:
        """The audio of every line. Either the whole request fits in what is left of
        the month, or nothing is sent. ``report`` hears ``sent`` (lines) and ``chars``
        once they are on their way, then ``done`` as each one arrives."""
        for line in lines:
            if len(line.text) > MAX_LINE_CHARS:
                raise ElevenLabsError(400, f"an ElevenLabs line is over {MAX_LINE_CHARS} characters; split it")
        month = time.strftime("%Y-%m")
        files = [self._file(line) for line in lines]
        waits: List[Future] = []
        with self._lock:
            new: Dict[str, Line] = {}
            for f, line in zip(files, lines):
                if f.name in self._running:
                    waits.append(self._running[f.name])
                elif not f.exists():
                    new[f.name] = line
            cost = sum(len(line.text) for line in new.values())
            if cost:
                left = self.monthly_chars - self._ledger().get(month, 0)
                if cost > left:
                    raise ElevenLabsError(402, f"this needs {cost} ElevenLabs characters but only {max(0, left)} "
                                               f"of {self.monthly_chars} are left for {month} "
                                               "(VIENEU_ELEVENLABS_MONTHLY_CHARS)")
                self._add(month, cost)
            for name, line in new.items():
                self._running[name] = self._pool.submit(self._fetch, line, self.folder / name, month)
                waits.append(self._running[name])
        report(sent=len(new), chars=cost)
        errors = []
        for done, w in enumerate(waits, 1):
            if (e := w.exception()) is not None:
                errors.append(e)
            report(done=done)
        if errors:                               # lines that did arrive are kept for the next try
            raise errors[0]
        import soundfile as sf
        out = []
        for f in files:
            wav, rate = sf.read(io.BytesIO(f.read_bytes()), dtype="float32")
            out.append(fit(wav, rate, out_rate))
        return out

    def _fetch(self, line: Line, path: Path, month: str) -> None:
        refund = False
        try:
            body: dict = {"text": line.text, "model_id": self.model, "language_code": "vi"}
            if line.voice.stability is not None:
                body["voice_settings"] = {"stability": line.voice.stability}
            for pause in (1, 3, None):
                r = self._http.post(API + line.voice.voice_id, params={"output_format": OUTPUT_FORMAT},
                                    headers={"xi-api-key": self._key}, json=body)
                if r.status_code != 429 or pause is None:
                    break
                time.sleep(pause)
            if r.status_code != 200:
                refund = True                    # refused, so not billed
                raise ElevenLabsError(502, f"ElevenLabs refused '{line.voice.name}' "
                                           f"({r.status_code}): {_reason(r)}")
            import soundfile as sf
            sf.info(io.BytesIO(r.content))       # never keep something that is not audio
            self._write(path, r.content)
        except ElevenLabsError:
            raise
        except Exception as e:  # noqa: BLE001 - may have been billed, so it stays counted
            raise ElevenLabsError(502, f"no usable audio from ElevenLabs: {type(e).__name__}") from e
        finally:
            with self._lock:
                self._running.pop(path.name, None)
                if refund:
                    self._add(month, -len(line.text))


def _reason(r) -> str:
    try:
        d = r.json()["detail"]
        return str(d.get("message") if isinstance(d, dict) else d)[:200]
    except Exception:  # noqa: BLE001
        return "no reason given"
