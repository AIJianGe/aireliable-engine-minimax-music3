"""MiniMaxMusic3Wrapper 单元测试（T104-3.1 / T104-3.2）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from engines.minimax_music3_7b3e9d21.config import EngineConfig
from engines.minimax_music3_7b3e9d21.music3_wrapper import (
    SCHEME_MAX_DURATION_SECONDS,
    MiniMaxMusic3Wrapper,
)


def _make_wrapper(tmp_path: Path) -> MiniMaxMusic3Wrapper:
    config = EngineConfig(
        models_root=tmp_path / "models",
        data_root=tmp_path / "data",
        project_root=tmp_path,
        output_root=tmp_path / "output",
        device="cpu",
    )
    return MiniMaxMusic3Wrapper(config)


class TestSchemeResolution:
    def test_cpu_defaults_to_lowvram(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        assert w._resolve_scheme("auto") == "lowvram"

    @pytest.mark.parametrize(
        "vram,expected",
        # balanced 需 ≥20GB：最大单组件 language_model fp16 即 15.99GiB（16GB 卡会 OOM）
        [(48.0, "full"), (24.0, "full"), (20.0, "balanced"), (16.0, "lowvram"), (12.0, "lowvram"), (8.0, "lowvram")],
    )
    def test_auto_by_total_vram(self, tmp_path: Path, monkeypatch, vram, expected):
        w = _make_wrapper(tmp_path)
        w._device = "cuda:0"
        monkeypatch.setattr(w, "_detect_total_vram_gb", lambda: vram)
        assert w._resolve_scheme("auto") == expected

    def test_detect_failure_falls_back_lowvram(self, tmp_path: Path, monkeypatch):
        w = _make_wrapper(tmp_path)
        w._device = "cuda:0"
        monkeypatch.setattr(w, "_detect_total_vram_gb", lambda: None)
        assert w._resolve_scheme("auto") == "lowvram"

    def test_explicit_scheme_honoured(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        assert w._resolve_scheme("balanced") == "balanced"
        assert w._resolve_scheme("FULL") == "full"

    def test_unknown_scheme_falls_back_auto(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        monkeypatch = pytest.MonkeyPatch()
        try:
            w._device = "cuda:0"
            monkeypatch.setattr(w, "_detect_total_vram_gb", lambda: 48.0)
            assert w._resolve_scheme("weird") == "full"
        finally:
            monkeypatch.undo()

    def test_duration_limits(self):
        assert SCHEME_MAX_DURATION_SECONDS["full"] == 300.0
        assert SCHEME_MAX_DURATION_SECONDS["balanced"] == 300.0
        assert SCHEME_MAX_DURATION_SECONDS["lowvram"] == 60.0


class TestStateAndErrors:
    def test_initial_state(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        assert w.is_loaded is False
        assert w.loaded_variant is None
        assert w.scheme is None
        assert w.device == "cpu"
        assert w.sample_rate == 44100
        assert w.get_vram_used() == 0

    def test_generate_without_load_raises(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        with pytest.raises(RuntimeError, match="模型未加载"):
            w.generate(lyrics="hi", style_prompt="pop", duration_seconds=15)

    def test_unload_when_not_loaded_is_noop(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        w.unload()
        assert w.is_loaded is False

    def test_count_tokens_heuristic(self, tmp_path: Path):
        w = _make_wrapper(tmp_path)
        assert w.count_tokens("") == 0
        assert w.count_tokens("你好世界") == 4
        assert w.count_tokens("abcdefgh") == 2

    def test_to_numpy_via_generate_helpers(self):
        import numpy as np

        from engines.minimax_music3_7b3e9d21.music3_wrapper import _to_numpy

        out = _to_numpy(np.zeros((2, 100), dtype=np.float16))
        assert out.shape == (100, 2)
        assert out.dtype == np.float32


class TestProcessMemoryTrim:
    def test_trim_does_not_raise(self):
        from engines.minimax_music3_7b3e9d21.music3_wrapper import _trim_process_memory

        _trim_process_memory()

    def test_unload_calls_trim(self, tmp_path: Path, monkeypatch):
        from engines.minimax_music3_7b3e9d21 import music3_wrapper as mw

        called = []
        monkeypatch.setattr(mw, "_trim_process_memory", lambda: called.append(True))
        w = _make_wrapper(tmp_path)
        w._pipe = object()  # 触发实际卸载分支
        w._loaded_variant = "MiniMax/MiniMax-Music3"
        w.unload()
        assert called == [True]
        assert w._pipe is None


class TestGenerateInstrumental:
    """纯音乐（歌词为空）时以 `[Instrumental]` 占位，满足上游非空校验。"""

    def _install_fake_torch(self, monkeypatch):
        import sys
        import types

        class _FakeGenerator:
            def __init__(self, device="cpu"):
                self.device = device
                self.seed = None

            def manual_seed(self, seed):
                self.seed = seed
                return self

        fake = types.ModuleType("torch")
        fake.Generator = _FakeGenerator
        monkeypatch.setitem(sys.modules, "torch", fake)

    def _fake_pipe(self, recorded: dict):
        import numpy as np

        def _call(**kwargs):
            recorded.update(kwargs)
            return [np.zeros((2, 441), dtype=np.float32)]

        return _call

    @pytest.mark.parametrize("lyrics", ["", "   ", "\n"])
    def test_empty_lyrics_uses_instrumental_tag(self, tmp_path: Path, monkeypatch, lyrics):
        import numpy as np

        from engines.minimax_music3_7b3e9d21.music3_wrapper import INSTRUMENTAL_LYRICS

        self._install_fake_torch(monkeypatch)
        w = _make_wrapper(tmp_path)
        w._device = "cpu"
        w._loaded_scheme = "full"
        recorded: dict = {}
        w._pipe = self._fake_pipe(recorded)
        w._pipe.sampling_rate = 44100

        audio, sr, used_seed = w.generate(
            lyrics=lyrics, style_prompt="calm piano", duration_seconds=15.0, seed=7,
        )
        assert recorded["lyrics"] == INSTRUMENTAL_LYRICS
        assert recorded["prompt"] == "calm piano"
        assert recorded["audio_duration"] == 15.0
        assert sr == 44100
        assert used_seed == 7
        assert isinstance(audio, np.ndarray) and audio.shape == (441, 2)

    def test_non_empty_lyrics_passed_through(self, tmp_path: Path, monkeypatch):
        self._install_fake_torch(monkeypatch)
        w = _make_wrapper(tmp_path)
        w._device = "cpu"
        w._loaded_scheme = "full"
        recorded: dict = {}
        w._pipe = self._fake_pipe(recorded)
        w._pipe.sampling_rate = 44100

        w.generate(lyrics="[Verse]\nhello", style_prompt="pop", duration_seconds=15.0, seed=7)
        assert recorded["lyrics"] == "[Verse]\nhello"
