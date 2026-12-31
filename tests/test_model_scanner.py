"""ModelScanner 单元测试（阶段 2 T104-2.5）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from engines.minimax_music3_7b3e9d21.model_scanner import ModelScanner


def _make_model_dir(root: Path, complete: bool = True) -> Path:
    """构造最小 diffusers ModularPipeline 目录树。"""
    base = root / "music" / "minimax_music3" / "base"
    base.mkdir(parents=True)
    (base / "modular_model_index.json").write_text("{}", encoding="utf-8")
    (base / "config.json").write_text("{}", encoding="utf-8")
    for comp in ("language_model", "transformer", "vocoder"):
        d = base / comp
        d.mkdir()
        if complete:
            (d / "config.json").write_text("{}", encoding="utf-8")
    return base


class TestLocalScan:
    def test_scan_complete_dir_returns_variant(self, tmp_path: Path):
        model_root = tmp_path / "music" / "minimax_music3"
        _make_model_dir(tmp_path)
        scanner = ModelScanner(model_root)

        variants = scanner.scan_variants()

        assert len(variants) == 1
        v = variants[0]
        assert v.name == "MiniMax/MiniMax-Music3"
        assert v.alias == "MiniMax-Music3"
        assert v.sample_rate == 44100
        assert v.max_duration_seconds == 300
        assert v.vram_required == 24576
        assert set(v.schemes) == {"full", "balanced", "lowvram"}

    def test_scan_missing_dir_returns_empty(self, tmp_path: Path):
        scanner = ModelScanner(tmp_path / "music" / "minimax_music3")
        assert scanner.scan_variants() == []

    def test_scan_incomplete_dir_returns_empty(self, tmp_path: Path):
        model_root = tmp_path / "music" / "minimax_music3"
        base = _make_model_dir(tmp_path, complete=False)
        # 缺 vocoder 校验文件不影响目录存在；移除标志文件模拟不完整
        (base / "modular_model_index.json").unlink()
        scanner = ModelScanner(model_root)

        assert scanner.scan_variants() == []


class TestResolvePath:
    def test_resolve_existing(self, tmp_path: Path):
        base = _make_model_dir(tmp_path)
        scanner = ModelScanner(tmp_path / "music" / "minimax_music3")

        assert scanner.resolve_variant_path("MiniMax/MiniMax-Music3") == base

    def test_resolve_nonexistent(self, tmp_path: Path):
        scanner = ModelScanner(tmp_path / "music" / "minimax_music3")
        assert scanner.resolve_variant_path("MiniMax/MiniMax-Music3") is None

    def test_resolve_unknown(self, tmp_path: Path):
        _make_model_dir(tmp_path)
        scanner = ModelScanner(tmp_path / "music" / "minimax_music3")
        assert scanner.resolve_variant_path("Other/Model") is None
