/* ============================================================
   MiniMax-Music3 音乐引擎 WebUI 逻辑（原生 JS，直连引擎 API）
   歌词编辑 / 曲风扩写 / 参数 / 结果与历史
   ============================================================ */
"use strict";

const API = "";  // 同源直连（引擎自身挂载 /ui）
const HISTORY_KEY = "mm3_history_v1";
const HISTORY_MAX = 20;

const $ = (id) => document.getElementById(id);

const state = {
  variants: [],
  generating: false,
  loading: false,
  history: [],
  lastStatus: null,
};

// SSE 阶段 → 中文（stage 定义见 progress_reporter.py）
const STAGE_TEXT = {
  "music.start": "开始生成",
  "music.model_ready": "模型就绪",
  "music.preparing": "预处理歌词与曲风",
  "music.generating": "生成音乐",
  "music.saving": "保存音频",
  "completed": "完成",
};

const MODE_CN = { text_to_song: "歌曲", instrumental: "纯音乐" };
const SCHEME_CN = { full: "full 常驻", balanced: "balanced 组件卸载", lowvram: "lowvram 逐层流式", auto: "自动" };

// ============================================================
// 初始化
// ============================================================
document.addEventListener("DOMContentLoaded", () => {
  loadHistory();
  bindLyrics();
  bindStyle();
  bindParams();
  bindEngine();
  bindGenerate();
  bindHistory();
  updateLyricsCount();
  updateStyleCount();
  updateSchemeDurationLimit();
  refreshStatus();
  refreshCapabilities();
  setInterval(refreshStatus, 15000);
});

// ============================================================
// 歌词编辑区
// ============================================================
function bindLyrics() {
  const ta = $("lyrics-input");
  ta.addEventListener("input", updateLyricsCount);

  document.querySelectorAll("#lyrics-tags .tag-btn").forEach((btn) => {
    btn.addEventListener("click", () => insertTag(btn.dataset.tag));
  });

  $("btn-clear-lyrics").addEventListener("click", () => {
    ta.value = "";
    updateLyricsCount();
    ta.focus();
  });

  $("lyrics-file-input").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      ta.value = String(reader.result || "").trim();
      updateLyricsCount();
    };
    reader.onerror = () => showError("读取 txt 文件失败");
    reader.readAsText(file, "utf-8");
    e.target.value = "";
  });

  $("instrumental-toggle").addEventListener("change", (e) => {
    const on = e.target.checked;
    ta.disabled = on;
    ta.style.opacity = on ? "0.55" : "1";
    document.querySelectorAll("#lyrics-tags .tag-btn").forEach((b) => { b.disabled = on; });
  });
}

function insertTag(tag) {
  const ta = $("lyrics-input");
  if (ta.disabled) return;
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? ta.value.length;
  const before = ta.value.slice(0, start);
  const after = ta.value.slice(end);
  const needNl = before && !before.endsWith("\n") ? "\n" : "";
  const insert = `${needNl}${tag}\n`;
  ta.value = before + insert + after;
  const pos = (before + insert).length;
  ta.focus();
  ta.setSelectionRange(pos, pos);
  updateLyricsCount();
}

// 与后端 count_tokens 启发式一致：CJK 1 token/字，其它约 4 字符/token
function estimateTokens(text) {
  if (!text) return 0;
  let cjk = 0;
  for (const ch of text) {
    const c = ch.codePointAt(0);
    if (c >= 0x4e00 && c <= 0x9fff) cjk += 1;
  }
  const other = text.length - cjk;
  return cjk + (other ? Math.max(1, Math.floor(other / 4)) : 0);
}

function updateLyricsCount() {
  const text = $("lyrics-input").value || "";
  const tokens = estimateTokens(text);
  const el = $("lyrics-count");
  el.textContent = `${text.length} 字符 · 约 ${tokens} token（上限 5000 token）`;
  el.style.color = tokens > 5000 ? "var(--error)" : "";
}

// ============================================================
// 曲风描述区
// ============================================================
function bindStyle() {
  $("style-input").addEventListener("input", updateStyleCount);
  $("btn-enhance").addEventListener("click", () => doRewrite(false));
  $("btn-assemble").addEventListener("click", () => doRewrite(true, false));
  $("btn-assemble-enhance").addEventListener("click", () => doRewrite(true, true));
}

function updateStyleCount() {
  const text = $("style-input").value || "";
  $("style-count").textContent = `${text.length} 字符`;
}

function collectStyleForm() {
  const bpmRaw = $("f-bpm").value.trim();
  return {
    genre: $("f-genre").value.trim(),
    bpm: bpmRaw ? parseInt(bpmRaw, 10) : null,
    key: $("f-key").value.trim(),
    mood: $("f-mood").value.trim(),
    vocal: $("f-vocal").value.trim(),
    instruments: $("f-instruments").value.trim(),
    scene: $("f-scene").value.trim(),
  };
}

function hasStyleForm() {
  const f = collectStyleForm();
  return Boolean(f.genre || f.bpm || f.key || f.mood || f.vocal || f.instruments || f.scene);
}

// 调用本地 /music/rewrite 扩写
// textOnly=true：只拼装表单（清空旧文本内容参与）；enhance 决定是否带入旧描述
async function doRewrite(fromForm, keepExistingText) {
  const text = fromForm && !keepExistingText ? "" : $("style-input").value.trim();
  if (!text && !hasStyleForm() && !(fromForm && keepExistingText)) {
    showError("请先输入曲风描述或填写结构化表单字段");
    return;
  }
  if (!fromForm && !text) {
    showError("请先输入曲风描述");
    return;
  }
  const btn = $("btn-enhance");
  btn.disabled = true;
  try {
    const payload = {
      text,
      ...collectStyleForm(),
      instrumental: $("instrumental-toggle").checked,
    };
    const r = await fetch(`${API}/music/rewrite`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    $("style-input").value = data.caption || "";
    updateStyleCount();
  } catch (err) {
    showError(`扩写失败：${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

// ============================================================
// 参数区
// ============================================================
function bindParams() {
  const slider = $("duration-slider");
  slider.addEventListener("input", () => {
    $("duration-val").textContent = `${slider.value}s`;
    document.querySelectorAll("#duration-quick .quick-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.duration === slider.value);
    });
  });
  document.querySelectorAll("#duration-quick .quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = Math.min(parseInt(btn.dataset.duration, 10), parseInt(slider.max, 10));
      slider.value = String(v);
      slider.dispatchEvent(new Event("input"));
    });
  });
  $("scheme-select").addEventListener("change", updateSchemeDurationLimit);
}

function updateSchemeDurationLimit() {
  const scheme = $("scheme-select").value;
  const slider = $("duration-slider");
  const hint = $("duration-hint");
  if (scheme === "lowvram") {
    slider.max = "60";
    if (parseInt(slider.value, 10) > 60) slider.value = "60";
    hint.textContent = "lowvram 档单首上限 60s（逐层流式约 55 倍时长，超出会被引擎拒绝）";
  } else {
    slider.max = "300";
    hint.textContent = "满血显存档最长 300s；lowvram 档单首上限 60s";
  }
  slider.dispatchEvent(new Event("input"));
}

// ============================================================
// 引擎状态 / 加载 / 卸载
// ============================================================
function bindEngine() {
  $("btn-refresh-status").addEventListener("click", () => { refreshStatus(); refreshCapabilities(); });
  $("btn-load").addEventListener("click", async () => {
    if (state.loading) return;
    try {
      await postLoad($("variant-select").value || null);
    } catch (err) {
      showError(`加载失败：${err.message}`);
    }
    refreshStatus();
  });
  $("btn-unload").addEventListener("click", async () => {
    try {
      const r = await fetch(`${API}/unload`, { method: "POST" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
    } catch (err) {
      showError(`卸载失败：${err.message}`);
    }
    refreshStatus();
  });
}

async function refreshStatus() {
  const badge = $("state-badge");
  const detail = $("state-detail");
  try {
    const r = await fetch(`${API}/status`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const st = await r.json();
    state.lastStatus = st;
    const ready = st.state === "ready";
    badge.className = "badge " + (ready ? "ready" : st.state === "error" ? "error" : st.state === "loading" ? "loading" : "");
    badge.textContent = ready ? "已就绪" : (st.state || "空闲");
    const extra = st.extra || {};
    const parts = [];
    if (extra.device_name) parts.push(extra.device_name);
    if (extra.scheme) parts.push(`档位 ${extra.scheme}`);
    if (st.vram_used) parts.push(`显存 ${st.vram_used}`);
    if (st.loaded_variant) parts.push(st.loaded_variant);
    detail.textContent = parts.join(" · ") || "—";
    return st;
  } catch (err) {
    badge.className = "badge error";
    badge.textContent = "未连接";
    detail.textContent = String(err.message || err);
    return null;
  }
}

async function refreshCapabilities() {
  try {
    const r = await fetch(`${API}/capabilities`);
    const cap = await r.json();
    state.variants = cap.variants || [];
    const sel = $("variant-select");
    const current = sel.value;
    sel.innerHTML = '<option value="">自动（默认模型）</option>';
    for (const v of state.variants) {
      const opt = document.createElement("option");
      opt.value = v.name;
      opt.textContent = `${v.alias || v.name}${v.available === false ? "（未就绪）" : ""}`;
      sel.appendChild(opt);
    }
    if (current && [...sel.options].some((o) => o.value === current)) sel.value = current;
    else if (cap.default_variant && state.variants.length >= 1) sel.value = "";
  } catch (err) {
    // 忽略能力刷新错误，避免影响主流程
  }
}

async function postLoad(variant) {
  state.loading = true;
  setProgress("正在加载模型…", 0, "模型加载约需 1–2 分钟，请耐心等待");
  try {
    const r = await fetch(`${API}/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variant: variant || null }),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || `HTTP ${r.status}`);
    }
  } finally {
    state.loading = false;
    $("progress-wrap").style.display = "none";
  }
}

// ============================================================
// 生成（auto-load + SSE 流）
// ============================================================
function bindGenerate() {
  $("btn-generate").addEventListener("click", generate);
  $("btn-error-close").addEventListener("click", () => { $("error-box").style.display = "none"; });
}

function collectInputs() {
  const instrumental = $("instrumental-toggle").checked;
  return {
    lyrics: instrumental ? "" : $("lyrics-input").value,
    style_prompt: $("style-input").value.trim(),
    duration_seconds: parseFloat($("duration-slider").value),
    instrumental,
    seed: parseInt($("seed-input").value, 10) || -1,
    num_outputs: parseInt($("num-outputs").value, 10) || 1,
    enhance_style: false,
    response_format: $("format-select").value,
    scheme: $("scheme-select").value,
  };
}

function validateBeforeGenerate(inputs) {
  if (!inputs.lyrics.trim() && !inputs.style_prompt) {
    return "歌词与曲风描述至少填写一个";
  }
  if (inputs.instrumental && !inputs.style_prompt) {
    return "纯音乐模式需要填写曲风描述";
  }
  if (!inputs.instrumental) {
    const tokens = estimateTokens(inputs.lyrics);
    if (tokens > 5000) return `歌词过长（约 ${tokens} token，上限 5000 token）`;
  }
  if (inputs.scheme === "lowvram" && inputs.duration_seconds > 60) {
    return "lowvram 档单首时长不能超过 60 秒";
  }
  return "";
}

async function generate() {
  if (state.generating) return;
  $("error-box").style.display = "none";

  const inputs = collectInputs();
  const errMsg = validateBeforeGenerate(inputs);
  if (errMsg) { showError(errMsg); return; }

  const variant = $("variant-select").value || null;
  state.generating = true;
  $("btn-generate").disabled = true;
  $("btn-generate").textContent = "生成中…";
  $("progress-wrap").style.display = "flex";

  try {
    // 1. auto-load（未就绪则加载）
    let st = await refreshStatus();
    if (!st || st.state !== "ready") {
      setProgress("正在加载模型…", 2, "首次加载约 1–2 分钟");
      await postLoad(variant);
      st = await refreshStatus();
      if (!st || st.state !== "ready") throw new Error("模型加载后仍未就绪");
    }

    // 2. SSE 推理
    setProgress("连接引擎…", 0, "");
    const body = { inputs };
    if (variant) body.variant = variant;
    const resp = await fetch(`${API}/infer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const e = await resp.json().catch(() => ({}));
      throw new Error(e.detail || `HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let finalResult = null;
    let finalTiming = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        let frame;
        try { frame = JSON.parse(line.slice(5)); } catch { continue; }
        const r = handleFrame(frame);
        if (r) { finalResult = r.result; finalTiming = r.timing; }
      }
    }

    if (!finalResult) throw new Error("SSE 流结束但未收到结果帧");

    showResult(finalResult, finalTiming);
    saveHistory(inputs, finalResult, finalTiming);
  } catch (err) {
    showError(`生成失败：${err.message}`);
  } finally {
    state.generating = false;
    $("btn-generate").disabled = false;
    $("btn-generate").textContent = "生成音乐";
    $("progress-wrap").style.display = "none";
    refreshStatus();
  }
}

function setProgress(text, pct, detail) {
  $("progress-wrap").style.display = "flex";
  $("progress-fill").style.width = `${pct}%`;
  $("progress-text").textContent = detail ? `${text} ${pct}% · ${detail}` : `${text} ${pct}%`;
}

function handleFrame(f) {
  if (f.stage === "error") {
    throw new Error((f.error && f.error.message) || "引擎错误");
  }
  const pct = Math.round((f.progress || 0) * 100);
  $("progress-fill").style.width = `${pct}%`;
  const stageText = STAGE_TEXT[f.stage] || f.stage;
  const msg = f.message || "";
  let extra = "";
  if (f.stage === "music.generating" && f.elapsed) {
    extra = `· 已用时 ${f.elapsed}s`;
  }
  $("progress-text").textContent = `${stageText} ${pct}% ${msg ? "· " + msg : ""} ${extra}`;
  if (f.stage === "completed" && f.result) {
    return { result: f.result, timing: f.timing || {} };
  }
  return null;
}

// ============================================================
// 结果展示
// ============================================================
function showResult(result, timing) {
  const view = $("result-view");
  const t = Date.now();
  const urls = (result.audio_urls && result.audio_urls.length) ? result.audio_urls : (result.audio_url ? [result.audio_url] : []);
  if (!urls.length) {
    view.innerHTML = '<p class="placeholder">生成完成但未返回音频地址</p>';
    return;
  }
  const seeds = result.seeds || [];
  view.innerHTML = urls.map((u, i) => {
    const audioUrl = `${u}?t=${t}`;
    const seedTxt = seeds[i] !== undefined ? `seed ${seeds[i]}` : `候选 ${i + 1}`;
    const suffix = u.split(".").pop();
    return `
      <div class="audio-result">
        <div class="media-label">
          <span>候选 ${i + 1} <span class="cand-tag">· ${seedTxt} · ${suffix}</span></span>
          <a class="btn btn-ghost btn-sm" href="${audioUrl}" download>下载 ${suffix}</a>
        </div>
        <audio src="${audioUrl}" controls preload="metadata"></audio>
      </div>`;
  }).join("");

  const meta = [];
  meta.push(`<span class="meta-chip">模式 ${MODE_CN[result.mode] || result.mode || "—"}</span>`);
  meta.push(`<span class="meta-chip">时长 ${result.duration != null ? Number(result.duration).toFixed(1) + "s" : "—"}</span>`);
  meta.push(`<span class="meta-chip">采样率 ${result.sample_rate || "—"}Hz</span>`);
  if (result.scheme) meta.push(`<span class="meta-chip">档位 ${SCHEME_CN[result.scheme] || result.scheme}</span>`);
  if (seeds.length) meta.push(`<span class="meta-chip">种子 ${seeds.join(", ")}</span>`);
  if (timing && timing.total_seconds != null) meta.push(`<span class="meta-chip">总耗时 ${Number(timing.total_seconds).toFixed(1)}s</span>`);
  $("result-meta").innerHTML = meta.join("");
}

// ============================================================
// 历史记录（localStorage，最多 20 条）
// ============================================================
function bindHistory() {
  $("btn-clear-history").addEventListener("click", () => {
    if (!state.history.length) return;
    if (!confirm("确定清空全部生成历史？")) return;
    state.history = [];
    persistHistory();
    renderHistory();
  });
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    state.history = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(state.history)) state.history = [];
  } catch (e) {
    state.history = [];
  }
  renderHistory();
}

function persistHistory() {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, HISTORY_MAX)));
  } catch (e) { /* 存储满/禁用时忽略 */ }
}

function saveHistory(inputs, result, timing) {
  const entry = {
    id: `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
    ts: Date.now(),
    inputs: {
      lyrics: inputs.lyrics,
      style_prompt: inputs.style_prompt,
      duration_seconds: inputs.duration_seconds,
      instrumental: inputs.instrumental,
      seed: inputs.seed,
      num_outputs: inputs.num_outputs,
      response_format: inputs.response_format,
      scheme: inputs.scheme,
    },
    result,
    timing: timing || {},
  };
  state.history.unshift(entry);
  if (state.history.length > HISTORY_MAX) state.history = state.history.slice(0, HISTORY_MAX);
  persistHistory();
  renderHistory();
}

function renderHistory() {
  const box = $("history-list");
  if (!state.history.length) {
    box.innerHTML = '<p class="placeholder">暂无历史记录（最多保留最近 20 条，存于本机浏览器）</p>';
    return;
  }
  box.innerHTML = state.history.map((h, idx) => {
    const d = new Date(h.ts);
    const time = `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
    const style = (h.inputs.style_prompt || "").replace(/\s+/g, " ").slice(0, 48) || "（无曲风描述）";
    const lyricsPreview = h.inputs.instrumental ? "纯音乐" : ((h.inputs.lyrics || "").replace(/\s+/g, " ").slice(0, 42) || "（无歌词）");
    const mode = h.inputs.instrumental ? "纯音乐" : "歌曲";
    return `
      <div class="history-item" data-idx="${idx}">
        <div class="h-top">
          <span class="h-title">${escapeHtml(style)}</span>
          <span>${time} · ${mode} · ${h.inputs.duration_seconds}s</span>
        </div>
        <div class="h-snippet">${escapeHtml(lyricsPreview)}</div>
        <div class="h-actions">
          <button class="btn btn-ghost btn-sm h-play" data-idx="${idx}">试听</button>
          <button class="btn btn-ghost btn-sm h-restore" data-idx="${idx}">恢复参数</button>
          <button class="btn btn-secondary btn-sm h-again" data-idx="${idx}">同参数再生成</button>
        </div>
      </div>`;
  }).join("");

  box.querySelectorAll(".h-play").forEach((b) => b.addEventListener("click", () => {
    const h = state.history[Number(b.dataset.idx)];
    if (h) showResult(h.result, h.timing || {});
  }));
  box.querySelectorAll(".h-restore").forEach((b) => b.addEventListener("click", () => {
    const h = state.history[Number(b.dataset.idx)];
    if (h) restoreParams(h.inputs);
  }));
  box.querySelectorAll(".h-again").forEach((b) => b.addEventListener("click", () => {
    const h = state.history[Number(b.dataset.idx)];
    if (!h) return;
    restoreParams(h.inputs);
    generate();
  }));
}

function restoreParams(inp) {
  if (!inp) return;
  $("lyrics-input").value = inp.lyrics || "";
  $("style-input").value = inp.style_prompt || "";
  $("instrumental-toggle").checked = Boolean(inp.instrumental);
  $("instrumental-toggle").dispatchEvent(new Event("change"));
  const slider = $("duration-slider");
  slider.max = "300";
  $("scheme-select").value = inp.scheme || "auto";
  slider.value = String(Math.min(300, Math.max(15, Number(inp.duration_seconds) || 60)));
  updateSchemeDurationLimit();
  slider.value = String(Math.min(parseInt(slider.max, 10), Math.max(15, Number(inp.duration_seconds) || 60)));
  slider.dispatchEvent(new Event("input"));
  $("seed-input").value = inp.seed != null ? inp.seed : -1;
  $("num-outputs").value = String(inp.num_outputs || 1);
  $("format-select").value = inp.response_format || "wav";
  updateLyricsCount();
  updateStyleCount();
}

// ============================================================
// 工具
// ============================================================
function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showError(msg) {
  $("error-text").textContent = msg;
  $("error-box").style.display = "block";
}
