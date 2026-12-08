"""Voices enrolled through POST /v1/voices, kept on disk so they survive a restart.

Each voice is two files in one folder: ``<hash>.json`` (name, description, gender,
style) and ``<hash>.npz`` (speaker embedding and reference codes). The file stem is a
hash of the voice name, so any name works as a filename. Writes go to a temp file
first, then replace the old one, so a crash never leaves a half-written voice.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

log = logging.getLogger("vieneu.custom_voices")

_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "voices_custom"


def custom_voices_dir() -> Optional[Path]:
    """``VIENEU_VOICES_DIR`` if set (``0`` turns the store off), else ``voices_custom/``
    at the repo root."""
    raw = os.environ.get("VIENEU_VOICES_DIR", "")
    if raw == "0":
        return None
    return Path(raw) if raw else _DEFAULT_DIR


def _stem(name: str) -> str:
    return hashlib.sha1(name.encode("utf-8")).hexdigest()[:20]


def _replace_atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def save_custom_voice(folder: Path, name: str, preset: Dict) -> None:
    """Write one voice (overwrites a voice with the same name)."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = _stem(name)
    emb = np.asarray(preset["speaker_emb"], dtype=np.float32)
    codes = preset.get("codes")
    arrays = {"speaker_emb": emb}
    if codes is not None:
        arrays["codes"] = np.asarray(codes, dtype=np.int64)
    _replace_atomic(folder / f"{stem}.npz", lambda f: np.savez(f, **arrays))
    meta = {
        "name": name,
        "description": preset.get("description", ""),
        "gender": preset.get("gender", ""),
        "style": preset.get("style"),
        "has_codes": codes is not None,
    }
    _replace_atomic(folder / f"{stem}.json",
                    lambda f: f.write(json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8")))


def load_custom_voices(folder: Optional[Path]) -> Iterator[Tuple[str, Dict]]:
    """Yield ``(name, preset)`` for every saved voice. A broken voice is logged and skipped."""
    if folder is None or not folder.is_dir():
        return
    for meta_path in sorted(folder.glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            name = meta["name"]
            with np.load(meta_path.with_suffix(".npz")) as z:
                emb = np.asarray(z["speaker_emb"], dtype=np.float32)
                codes = np.asarray(z["codes"], dtype=np.int64) if meta.get("has_codes") else None
            yield name, {
                "description": meta.get("description", ""),
                "gender": meta.get("gender", ""),
                "style": meta.get("style"),
                "speaker_emb": emb,
                "codes": codes,
            }
        except Exception as e:  # noqa: BLE001
            log.warning("skipping saved voice %s: %s", meta_path.name, e)
