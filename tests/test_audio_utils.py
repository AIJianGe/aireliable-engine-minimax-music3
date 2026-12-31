"""audio_utils 单元测试（T104-3.6 落盘辅助）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from engines.minimax_music3_7b3e9d21.audio_utils import (
    get_audio_duration,
    normalize_samples,
    to_soundfile_array,
)


class TestArrayHelpers:
    def test_channel_first_transposed(self):
        arr = np.zeros((2, 44100), dtype=np.float16)
        out = to_soundfile_array(arr)
        assert out.shape == (44100, 2)
        assert out.dtype == np.float32

    def test_mono_kept(self):
        arr = np.zeros((44100,), dtype=np.float32)
        out = to_soundfile_array(arr)
        assert out.shape == (44100,)

    def test_squeeze_leading_dims(self):
        arr = np.zeros((1, 2, 1000), dtype=np.float32)
        out = to_soundfile_array(arr)
        assert out.shape == (1000, 2)

    def test_normalize_scales_peak(self):
        arr = np.array([0.0, 2.0, -4.0], dtype=np.float32)
        out = normalize_samples(arr)
        assert np.max(np.abs(out)) == pytest.approx(1.0)

    def test_duration(self):
        assert get_audio_duration(np.zeros((44100, 2)), 44100) == pytest.approx(1.0)
        assert get_audio_duration(np.zeros((22050,)), 44100) == pytest.approx(0.5)
        assert get_audio_duration(np.zeros((0, 2)), 44100) == 0.0


class TestSaveAudio:
    def test_save_wav(self, tmp_path: Path):
        sf = pytest.importorskip("soundfile")
        from engines.minimax_music3_7b3e9d21.audio_utils import save_audio

        data = np.zeros((44100, 2), dtype=np.float32)
        out = save_audio(data, 44100, tmp_path / "a.wav", "wav")
        assert out.exists() and out.name == "a.wav"
        info = sf.info(str(out))
        assert info.samplerate == 44100
        assert info.channels == 2

    def test_unsupported_format_falls_back_to_wav(self, tmp_path: Path):
        pytest.importorskip("soundfile")
        from engines.minimax_music3_7b3e9d21.audio_utils import save_audio

        data = np.zeros((4410, 2), dtype=np.float32)
        out = save_audio(data, 44100, tmp_path / "b.mp3", "mp3")
        # 支持 mp3 写入则保留 .mp3，否则降级 .wav
        assert out.suffix in (".mp3", ".wav")
        assert out.exists()
