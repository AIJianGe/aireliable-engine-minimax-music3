"""caption_rewriter 单元测试（T104-3.5 本地词库扩写）。"""

from __future__ import annotations

from engines.minimax_music3_7b3e9d21.caption_rewriter import (
    describe_rewriter,
    is_structured_caption,
    rewrite_caption,
)


class TestStructuredPassthrough:
    def test_already_structured_returns_as_is(self):
        src = (
            "Global Metadata: Genre: jazz; BPM: 90.\n"
            "Vocal Details: female vocal.\n"
            "Arrangement: piano and bass."
        )
        assert is_structured_caption(src)
        assert rewrite_caption(src) == src

    def test_structured_with_form_fields_still_rewrites(self):
        src = (
            "Global Metadata: Genre: jazz.\n"
            "Vocal Details: female vocal.\n"
            "Arrangement: piano."
        )
        out = rewrite_caption(src, genre="rock")
        assert "Genre: rock" in out
        assert out != src


class TestRewrite:
    def test_chinese_prompt_maps_to_english_sections(self):
        out = rewrite_caption("治愈的流行女声，钢琴伴奏，夜晚")
        assert out.startswith("Global Metadata:")
        assert "Vocal Details:" in out
        assert "Arrangement:" in out
        assert "pop" in out
        assert "female vocal" in out
        assert "piano" in out
        assert "late-night" in out

    def test_bpm_and_key_detected(self):
        out = rewrite_caption("upbeat rock song 128 bpm in A minor with electric guitar")
        assert "BPM: 128" in out
        assert "Key: A minor" in out
        assert "rock" in out
        assert "electric guitar" in out

    def test_instrumental_forces_no_vocals(self):
        out = rewrite_caption("sad piano", instrumental=True)
        assert "Instrumental, no lead vocals." in out
        assert "melancholic and tender" in out

    def test_form_fields_override_text(self):
        out = rewrite_caption(
            "随便写的一句话",
            genre="synthwave",
            bpm=110,
            key="C major",
            mood="dreamy",
            vocal="duet vocals",
            instruments="synth, drums",
            scene="night",
        )
        assert "Genre: synthwave" in out
        assert "BPM: 110" in out
        assert "Key: C major" in out
        assert "dreamy" in out
        assert "duet vocals" in out
        assert "synth" in out and "drums" in out

    def test_empty_text_returns_structured_defaults(self):
        out = rewrite_caption("")
        assert "Global Metadata:" in out
        assert "Vocal Details:" in out
        assert "Arrangement:" in out

    def test_original_notes_preserved(self):
        out = rewrite_caption("a very specific custom vibe xyzzy")
        assert "xyzzy" in out

    def test_lexicon_summary(self):
        d = describe_rewriter()
        assert d["genres"] > 10
        assert d["instruments"] > 10
