"""WebUI 静态资源与许可展示的最小校验（T104-4.4 / D104-8）。"""

from __future__ import annotations

from pathlib import Path

from engines.minimax_music3_7b3e9d21 import ui


def _read(name: str) -> str:
    return (Path(ui.WEBUI_DIR) / name).read_text(encoding="utf-8")


def test_webui_files_exist():
    for name in ("index.html", "style.css", "app.js"):
        p = Path(ui.WEBUI_DIR) / name
        assert p.is_file(), f"缺少 WebUI 文件: {p}"
        assert p.stat().st_size > 500


def test_index_references_assets_and_sdk():
    html = _read("index.html")
    assert 'href="style.css"' in html
    assert 'src="app.js"' in html
    assert "/sdk/model-inventory.js" in html
    assert "sdk-model-inventory" in html


def test_license_bar_shows_weight_and_license():
    html = _read("index.html")
    assert ui.WEIGHT_DISPLAY_NAME in html
    assert ui.WEIGHT_LICENSE_NAME in html
    # 固定底栏必须存在且出现在页面中
    assert 'id="license-bar"' in html
    assert "Acceptable Use Policy" in html or "AUP" in html


def test_four_panels_present():
    html = _read("index.html")
    for panel_id in ("panel-lyrics", "panel-style", "panel-params", "panel-result"):
        assert f'id="{panel_id}"' in html, f"缺少功能块 {panel_id}"


def test_key_controls_present():
    html = _read("index.html")
    for ctrl_id in (
        "lyrics-input",
        "lyrics-tags",
        "lyrics-count",
        "style-input",
        "style-form",
        "btn-enhance",
        "btn-assemble",
        "variant-select",
        "btn-load",
        "btn-unload",
        "duration-slider",
        "instrumental-toggle",
        "seed-input",
        "num-outputs",
        "scheme-select",
        "format-select",
        "btn-generate",
        "progress-wrap",
        "result-view",
        "history-list",
    ):
        assert f'id="{ctrl_id}"' in html, f"缺少控件 {ctrl_id}"


def test_app_js_wires_endpoints():
    js = _read("app.js")
    for token in ("/infer", "/load", "/unload", "/status", "/capabilities", "/music/rewrite"):
        assert token in js, f"app.js 未调用 {token}"
    assert "mm3_history_v1" in js
    assert "completed" in js
