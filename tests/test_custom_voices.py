import numpy as np

from vieneu_utils.custom_voices import (
    custom_voices_dir, load_custom_voices, save_custom_voice,
)


def _preset(seed, codes=True):
    rng = np.random.default_rng(seed)
    return {
        "description": "giọng thử", "gender": "female", "style": "neutral",
        "speaker_emb": rng.standard_normal(16).astype(np.float32),
        "codes": rng.integers(0, 1000, size=(5, 16)).astype(np.int64) if codes else None,
    }


def test_round_trip(tmp_path):
    p = _preset(1)
    save_custom_voice(tmp_path, "Bà Cụ", p)
    got = dict(load_custom_voices(tmp_path))
    assert set(got) == {"Bà Cụ"}
    g = got["Bà Cụ"]
    np.testing.assert_array_equal(g["speaker_emb"], p["speaker_emb"])
    np.testing.assert_array_equal(g["codes"], p["codes"])
    assert g["description"] == "giọng thử" and g["gender"] == "female" and g["style"] == "neutral"


def test_no_codes_round_trip(tmp_path):
    save_custom_voice(tmp_path, "Ông Cụ", _preset(2, codes=False))
    (name, g), = load_custom_voices(tmp_path)
    assert name == "Ông Cụ" and g["codes"] is None


def test_same_name_overwrites(tmp_path):
    save_custom_voice(tmp_path, "Bé", _preset(3))
    newer = _preset(4)
    save_custom_voice(tmp_path, "Bé", newer)
    loaded = list(load_custom_voices(tmp_path))
    assert len(loaded) == 1
    np.testing.assert_array_equal(loaded[0][1]["speaker_emb"], newer["speaker_emb"])


def test_broken_file_is_skipped(tmp_path):
    save_custom_voice(tmp_path, "Ok", _preset(5))
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert [n for n, _ in load_custom_voices(tmp_path)] == ["Ok"]


def test_missing_folder_loads_nothing(tmp_path):
    assert list(load_custom_voices(tmp_path / "nope")) == []
    assert list(load_custom_voices(None)) == []


def test_env_zero_disables(monkeypatch):
    monkeypatch.setenv("VIENEU_VOICES_DIR", "0")
    assert custom_voices_dir() is None
