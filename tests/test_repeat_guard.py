import numpy as np
from types import SimpleNamespace

from vieneu_utils.core_utils import (
    BABBLE_MAX_SYLLABLES, REPEAT_GUARD_MAX_SYL, REPEAT_MAX_FRAMES_PER_SYL,
    REPEAT_SLACK_FRAMES, repeat_frame_limit, syllable_count,
)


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


def _guard(takes, retries=2):
    from vieneu.v3turbo import CODEC_SAMPLES_PER_FRAME, V3TurboVieNeuTTS as V3Turbo
    calls = iter(takes)
    fake = SimpleNamespace(
        babble_retries=retries,
        engine=SimpleNamespace(infer=lambda **kw: np.zeros(int(next(calls) * CODEC_SAMPLES_PER_FRAME), np.float32)),
    )
    out = V3Turbo._without_repeat(fake, {}, 50)
    return len(out) / CODEC_SAMPLES_PER_FRAME


def test_without_repeat_keeps_good_first_take():
    assert _guard([40]) == 40


def test_without_repeat_regenerates_long_take():
    assert _guard([88, 41]) == 41


def test_without_repeat_keeps_shortest_when_all_long():
    assert _guard([90, 70, 80], retries=2) == 70
