"""MiniMax Music 3 引擎 WebUI 入口。

本引擎 WebUI 采用原生 HTML/CSS/JS 三件套（``webui/`` 目录，由 ``server.py``
挂载到 ``/ui``），提供四大功能块：
- 歌词编辑区（段落标签 / 导入 txt / 清空 / token 估算）
- 曲风描述区（自由输入 + 结构化表单 + 一键扩写 / 拼装）
- 参数与结果区（模型加载卸载 / 时长 / 纯音乐 / seed / 候选数 / scheme / 格式 / 进度 / 多候选试听下载）
- 许可展示（固定底栏展示 “MiniMax-Music3” 与许可 / AUP 提示，D104-8 要求）
"""

from __future__ import annotations

from pathlib import Path

WEBUI_DIR = Path(__file__).parent / "webui"

# 许可展示标识（D104-8：商业界面必须显著展示 “MiniMax-Music3”）
WEIGHT_DISPLAY_NAME = "MiniMax-Music3"
WEIGHT_LICENSE_NAME = "MiniMax-Music3 Community License"
