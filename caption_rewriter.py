"""曲风描述扩写（本地词库版 caption rewriter）。

对应官方 ``music-caption-rewriter`` 的本地化移植（无外部 API、无网络依赖）：
把一句自然语言（中/英文）或结构化表单拼装为官方推荐的 **Structured Caption**
三段式：

    Global Metadata: Genre: ...; BPM: ...; Key: ...; Mood: ...
    Vocal Details: ...
    Arrangement: ...

说明：上游的完整词库未随模型权重分发，本模块内置覆盖常见曲风/情绪/人声/乐器/
场景的中英词表，按关键词匹配生成结构化提示词；已结构化的输入原样返回，避免重复
包装。匹配不到的部分保留用户原文的关键短语，不做虚构。
"""

from __future__ import annotations

import re
from typing import Any, Optional

# ===== 本地词库（中文/英文关键词 → 英文描述）=====

GENRE_LEXICON: dict[str, str] = {
    "pop": "pop", "流行": "pop",
    "rock": "rock", "摇滚": "rock",
    "folk": "folk", "民谣": "folk",
    "jazz": "jazz", "爵士": "jazz",
    "electronic": "electronic", "edm": "electronic dance music", "电子": "electronic",
    "hip hop": "hip-hop", "hip-hop": "hip-hop", "rap": "hip-hop", "说唱": "hip-hop",
    "classical": "classical", "古典": "classical",
    "country": "country", "乡村": "country",
    "r&b": "R&B", "rnb": "R&B", "节奏布鲁斯": "R&B",
    "metal": "metal", "金属": "metal",
    "lo-fi": "lo-fi", "lofi": "lo-fi", "低保真": "lo-fi",
    "ballad": "ballad", "抒情": "ballad",
    "city pop": "city pop", "城市流行": "city pop",
    "guofeng": "Chinese traditional style", "古风": "Chinese traditional style",
    "国风": "Chinese traditional style",
    "synthwave": "synthwave", "合成器浪潮": "synthwave",
    "ambient": "ambient", "氛围": "ambient",
    "funk": "funk", "放克": "funk",
    "soul": "soul", "灵魂乐": "soul",
    "reggae": "reggae", "雷鬼": "reggae",
    "soundtrack": "cinematic soundtrack", "原声": "cinematic soundtrack",
    "民乐": "Chinese traditional music",
}

MOOD_LEXICON: dict[str, str] = {
    "happy": "happy and uplifting", "欢快": "happy and uplifting",
    "开心": "happy and cheerful", "快乐": "happy and cheerful",
    "sad": "melancholic and tender", "伤感": "melancholic and tender",
    "悲伤": "sad and emotional", "忧伤": "melancholic and tender",
    "energetic": "energetic and driving", "热血": "energetic and passionate",
    "激昂": "passionate and rousing", "燃": "energetic and driving",
    "calm": "calm and soothing", "治愈": "warm and healing",
    "平静": "calm and peaceful", "舒缓": "relaxed and soothing",
    "romantic": "romantic and warm", "浪漫": "romantic and warm",
    "dreamy": "dreamy and ethereal", "梦幻": "dreamy and ethereal",
    "nostalgic": "nostalgic and wistful", "怀旧": "nostalgic and wistful",
    "dark": "dark and moody", "暗黑": "dark and moody",
    "epic": "epic and cinematic", "史诗": "epic and cinematic",
    "warm": "warm and intimate", "温暖": "warm and intimate",
    "lonely": "lonely and reflective", "孤独": "lonely and reflective",
    "hopeful": "hopeful and uplifting", "充满希望": "hopeful and uplifting",
}

VOCAL_LEXICON: dict[str, str] = {
    "male": "male vocal", "男声": "male vocal", "男歌手": "male vocal",
    "female": "female vocal", "女声": "female vocal", "女歌手": "female vocal",
    "child": "child vocal", "童声": "child vocal",
    "duet": "duet vocals", "对唱": "duet vocals",
    "choir": "choir harmonies", "合唱": "choir harmonies", "和声": "stacked harmonies",
    "rap": "rap vocal", "说唱": "rap vocal",
    "breathy": "soft breathy delivery", "气声": "soft breathy delivery",
    "powerful": "powerful belting vocal", "高音": "powerful high-register vocal",
    "whisper": "whispered vocal", "耳语": "whispered vocal",
    "instrumental": "instrumental, no vocals", "纯音乐": "instrumental, no vocals",
    "无人声": "instrumental, no vocals",
}

INSTRUMENT_LEXICON: dict[str, str] = {
    "piano": "piano", "钢琴": "piano",
    "guitar": "guitar", "吉他": "guitar",
    "acoustic guitar": "acoustic guitar", "木吉他": "acoustic guitar",
    "electric guitar": "electric guitar", "电吉他": "electric guitar",
    "bass": "bass", "贝斯": "bass",
    "drum": "drums", "drums": "drums", "鼓": "drums", "架子鼓": "drums",
    "synth": "synth", "synthesizer": "synth", "合成器": "synth",
    "strings": "strings", "弦乐": "strings",
    "violin": "violin", "小提琴": "violin",
    "cello": "cello", "大提琴": "cello",
    "saxophone": "saxophone", "sax": "saxophone", "萨克斯": "saxophone",
    "flute": "flute", "长笛": "flute",
    "erhu": "erhu", "二胡": "erhu",
    "guzheng": "guzheng", "古筝": "guzheng",
    "dizi": "dizi", "笛子": "dizi",
    "organ": "organ", "风琴": "organ",
    "orchestra": "orchestra", "管弦乐": "orchestra",
}

SCENE_LEXICON: dict[str, str] = {
    "night": "late-night atmosphere", "夜晚": "late-night atmosphere", "深夜": "late-night atmosphere",
    "sunrise": "sunrise atmosphere", "清晨": "early-morning atmosphere", "早晨": "morning atmosphere",
    "rain": "rainy-day atmosphere", "雨天": "rainy-day atmosphere", "下雨": "rainy-day atmosphere",
    "summer": "summer atmosphere", "夏天": "summer atmosphere", "夏日": "summer atmosphere",
    "winter": "winter atmosphere", "冬天": "winter atmosphere",
    "city": "city atmosphere", "城市": "city atmosphere",
    "forest": "forest atmosphere", "森林": "forest atmosphere",
    "sea": "ocean-side atmosphere", "海边": "ocean-side atmosphere", "大海": "ocean-side atmosphere",
    "cafe": "coffee-shop atmosphere", "咖啡馆": "coffee-shop atmosphere",
    "road trip": "open-road driving atmosphere", "公路旅行": "open-road driving atmosphere",
    "party": "party atmosphere", "派对": "party atmosphere",
    "wedding": "wedding atmosphere", "婚礼": "wedding atmosphere",
    "game": "video-game soundtrack feel", "游戏": "video-game soundtrack feel",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_BPM_RE = re.compile(r"(\d{2,3})\s*(?:bpm|拍)", re.IGNORECASE)
_KEY_RE = re.compile(r"\b([A-G](?:#|b)?)\s*(major|minor)\b", re.IGNORECASE)
_STRUCTURED_MARKERS = ("global metadata", "vocal details", "arrangement:")


def _match_lexicon(text: str, lexicon: dict[str, str]) -> list[str]:
    """在文本中匹配词库（按关键词长度降序，避免短词抢先命中）。"""
    lowered = text.lower()
    hits: list[str] = []
    seen: set[str] = set()
    for key in sorted(lexicon, key=len, reverse=True):
        if key.lower() in lowered:
            val = lexicon[key]
            if val not in seen:
                seen.add(val)
                hits.append(val)
    return hits


def is_structured_caption(text: str) -> bool:
    """判断文本是否已是 Structured Caption（避免重复扩写）。"""
    low = (text or "").lower()
    return sum(1 for m in _STRUCTURED_MARKERS if m in low) >= 2


def _clean_phrase(text: str) -> str:
    """去掉中文/英文标点两端的空白，压缩多空白。"""
    return re.sub(r"\s+", " ", (text or "").strip(" \t\r\n,，。.;；:：!！?？"))


def rewrite_caption(
    text: str = "",
    *,
    genre: str = "",
    bpm: Optional[int] = None,
    key: str = "",
    mood: str = "",
    vocal: str = "",
    instruments: str = "",
    scene: str = "",
    instrumental: bool = False,
) -> str:
    """把一句话描述 / 结构化表单拼装为 Structured Caption 三段式。

    Args:
        text: 用户自然语言描述（中/英文）
        genre/bpm/key/mood/vocal/instruments/scene: 结构化表单字段（优先于文本匹配）
        instrumental: 纯音乐（强制无歌词人声）

    Returns:
        结构化曲风描述文本（Global Metadata / Vocal Details / Arrangement）
    """
    source = _clean_phrase(text)
    if is_structured_caption(source) and not any(
        [genre, bpm, key, mood, vocal, instruments, scene]
    ):
        return (text or "").strip()

    hit_genres = _match_lexicon(source, GENRE_LEXICON)
    hit_moods = _match_lexicon(source, MOOD_LEXICON)
    hit_vocals = _match_lexicon(source, VOCAL_LEXICON)
    hit_instruments = _match_lexicon(source, INSTRUMENT_LEXICON)
    hit_scenes = _match_lexicon(source, SCENE_LEXICON)

    # 表单字段优先（人工选择覆盖自动匹配）
    if genre.strip():
        hit_genres = [genre.strip()] + [g for g in hit_genres if g != genre.strip()]
    if mood.strip():
        hit_moods = [mood.strip()] + [m for m in hit_moods if m != mood.strip()]
    if vocal.strip():
        hit_vocals = [vocal.strip()] + [v for v in hit_vocals if v != vocal.strip()]
    if instruments.strip():
        parts = [p.strip() for p in re.split(r"[,，、/]", instruments) if p.strip()]
        hit_instruments = parts + [i for i in hit_instruments if i not in parts]
    if scene.strip():
        hit_scenes = [scene.strip()] + [s for s in hit_scenes if s != scene.strip()]

    # 自动识别 BPM / 调性
    if bpm is None:
        m = _BPM_RE.search(source)
        if m:
            try:
                bpm = int(m.group(1))
            except ValueError:
                bpm = None
    if not key.strip():
        mk = _KEY_RE.search(source)
        if mk:
            key = f"{mk.group(1).upper()} {mk.group(2).lower()}"

    # ===== Global Metadata =====
    meta: list[str] = []
    if hit_genres:
        meta.append(f"Genre: {', '.join(hit_genres[:2])}")
    else:
        meta.append("Genre: contemporary song")
    if bpm:
        meta.append(f"BPM: {int(bpm)}")
    if key.strip():
        meta.append(f"Key: {key.strip()}")
    if hit_moods:
        meta.append(f"Mood: {', '.join(hit_moods[:2])}")
    else:
        meta.append("Mood: expressive and well-balanced")
    if hit_scenes:
        meta.append(f"Atmosphere: {', '.join(hit_scenes[:2])}")

    # ===== Vocal Details =====
    if instrumental:
        vocal_line = "Instrumental, no lead vocals."
    elif hit_vocals:
        vocal_line = f"Lead vocals: {', '.join(hit_vocals[:3])}."
    else:
        vocal_line = "Lead vocals: clear, expressive lead vocal with natural phrasing."

    # ===== Arrangement =====
    if hit_instruments:
        arr = f"Instruments: {', '.join(hit_instruments[:4])}."
    else:
        arr = "Instruments: balanced modern arrangement with clear low-end and bright top-end."
    if source and not is_structured_caption(source):
        # 保留用户原文要点，防止关键风格信息在匹配中丢失
        preview = source[:180]
        arr += f" Style notes: {preview}"
    elif hit_genres or hit_moods:
        arr += " Builds gently from verse to a memorable chorus, with dynamic contrast."

    return (
        f"Global Metadata: {'; '.join(meta)}.\n"
        f"Vocal Details: {vocal_line}\n"
        f"Arrangement: {arr}"
    )


def describe_rewriter() -> dict[str, Any]:
    """返回词库规模摘要（/music/rewrite 诊断与测试用）。"""
    return {
        "genres": len(GENRE_LEXICON),
        "moods": len(MOOD_LEXICON),
        "vocals": len(VOCAL_LEXICON),
        "instruments": len(INSTRUMENT_LEXICON),
        "scenes": len(SCENE_LEXICON),
    }
