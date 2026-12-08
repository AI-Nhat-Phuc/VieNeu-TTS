import numpy as np
from types import SimpleNamespace

from vieneu_utils.core_utils import (
    BABBLE_MAX_SYLLABLES, REPEAT_GUARD_MAX_SYL, REPEAT_MAX_FRAMES_PER_SYL,
    REPEAT_SLACK_FRAMES, repeat_frame_limit, syllable_count, trim_repeat_tail,
)
from vieneu.v3turbo import CODEC_SAMPLES_PER_FRAME


def _ph(n):
    return " ".join(["tˈaː"] * n) + "."


def test_repeat_frame_limit_range():
    assert repeat_frame_limit("") is None
    assert repeat_frame_limit(_ph(BABBLE_MAX_SYLLABLES)) is None        # babble guard's job
    assert repeat_frame_limit(_ph(REPEAT_GUARD_MAX_SYL + 1)) is None    # long line: streamed as before
    assert repeat_frame_limit(_ph(4) + " <|emotion_1|>") is None        # cue lines vary in length
    n = 8
    assert syllable_count(_ph(n)) == n
    assert repeat_frame_limit(_ph(n)) == REPEAT_SLACK_FRAMES + int(np.ceil(REPEAT_MAX_FRAMES_PER_SYL * n))


def test_seen_case_is_caught():
    # 2026-12-07: an 8-syllable line came out 7.0 s (88 frames) instead of 3.3 s (41 frames)
    limit = repeat_frame_limit(_ph(8))
    assert 41 <= limit < 88


def _run(takes, limit=50, sr=48_000):
    """Run ``_without_repeat`` on fake engine takes (each a float array); returns (out, calls)."""
    from vieneu.v3turbo import V3TurboVieNeuTTS as V3Turbo
    calls = {"n": 0}
    it = iter(takes)

    def infer(**kw):
        calls["n"] += 1
        return np.asarray(next(it), dtype=np.float32)

    fake = SimpleNamespace(sample_rate=sr, babble_retries=2, engine=SimpleNamespace(infer=infer))
    out = V3Turbo._without_repeat(fake, {}, limit)
    return out, calls["n"]


def _frames_take(frames):
    return np.zeros(int(frames * CODEC_SAMPLES_PER_FRAME), np.float32)


def test_without_repeat_keeps_good_first_take():
    out, n = _run([_frames_take(40)])
    assert n == 1 and len(out) == 40 * CODEC_SAMPLES_PER_FRAME


def test_without_repeat_regenerates_long_take():
    out, n = _run([_frames_take(88), _frames_take(41)])
    assert n == 2 and len(out) == 41 * CODEC_SAMPLES_PER_FRAME


def test_without_repeat_uses_four_retries():
    # every take is too long: 1 first try + 4 retries = 5 calls, shortest kept
    out, n = _run([_frames_take(90), _frames_take(70), _frames_take(80),
                   _frames_take(85), _frames_take(95)])
    assert n == 5 and len(out) == 70 * CODEC_SAMPLES_PER_FRAME


def _tone(seconds, sr=48_000, amp=0.3, hz=220.0):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _quiet(seconds, sr=48_000, rng=np.random.default_rng(0)):
    # about -54 dBFS, well under the -35 dBFS silence threshold
    return (0.002 * rng.standard_normal(int(seconds * sr))).astype(np.float32)


def test_trim_tail_cuts_long_silence_then_blip():
    # speech 1.2 s, ~3 s near-silence, loud 0.27 s blip -> keep speech + 0.15 s
    wav = np.concatenate([_tone(1.2), _quiet(3.0), _tone(0.27, amp=0.5, hz=900.0)])
    trimmed = trim_repeat_tail(wav, 48_000)
    assert trimmed is not None
    assert abs(len(trimmed) / 48_000 - 1.35) < 0.03


def test_trim_tail_leaves_short_gaps_alone():
    wav = np.concatenate([_tone(1.0), _quiet(0.3), _tone(1.0)])
    assert trim_repeat_tail(wav, 48_000) is None


def test_trim_tail_none_for_silence_only():
    assert trim_repeat_tail(_quiet(2.0), 48_000) is None


def test_without_repeat_trims_still_long_take():
    wav = np.concatenate([_tone(1.2), _quiet(3.0), _tone(0.27, amp=0.5, hz=900.0)])
    # every regeneration is still too long (sized in frames, like the real engine)
    out, n = _run([wav] * 5, limit=50)
    assert n == 5
    assert len(out) < len(wav)
    assert abs(len(out) / 48_000 - 1.35) < 0.03
