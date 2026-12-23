import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.model import (
    get_error_cases,
    predict_all_models,
    preprocess_uploaded_image,
    train_digit_bundle,
)

st.set_page_config(
    page_title="InkLens Vision | Handwritten Digit Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #E5E7EB;
    }

    .stApp {
        background-color: #090B0E;
        background-image:
            radial-gradient(circle at 12% 0%, rgba(245, 158, 11, 0.12), transparent 36%),
            radial-gradient(circle at 88% 4%, rgba(56, 189, 248, 0.10), transparent 34%),
            linear-gradient(rgba(148, 163, 184, 0.035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(148, 163, 184, 0.035) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
    }

    .block-container {
        max-width: 1220px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .ink-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid rgba(245, 158, 11, 0.22);
    }

    .ink-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #F9FAFB;
        margin: 0;
        line-height: 1.05;
    }

    .ink-title span {
        color: #F59E0B;
    }

    .ink-sub {
        font-size: 0.86rem;
        color: #9CA3AF;
        margin-top: 0.3rem;
    }

    .ink-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.11);
        border: 1px solid rgba(245, 158, 11, 0.35);
        padding: 0.38rem 0.82rem;
        border-radius: 6px;
        letter-spacing: 0.03em;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 19, 25, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 14px !important;
        padding: 0.55rem 0.7rem;
    }

    .kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #F59E0B;
        margin-bottom: 0.2rem;
    }

    .card-hdr {
        font-family: 'Syne', sans-serif;
        font-size: 1.06rem;
        font-weight: 700;
        color: #F9FAFB;
        margin-bottom: 0.75rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(9, 11, 14, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        color: #FCD34D;
    }

    .consensus-card {
        background: rgba(9, 11, 14, 0.85);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin-bottom: 0.8rem;
    }

    .big-digit {
        font-family: 'Syne', sans-serif;
        font-size: 3.4rem;
        font-weight: 800;
        line-height: 1;
        color: #F59E0B;
    }

    .pill-agree {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(52, 211, 153, 0.38);
        padding: 0.25rem 0.7rem;
        border-radius: 6px;
        margin-top: 0.45rem;
    }

    .err-card {
        background: rgba(9, 11, 14, 0.82);
        border: 1px solid rgba(244, 63, 94, 0.28);
        border-radius: 10px;
        padding: 0.65rem;
        text-align: center;
        margin-bottom: 0.65rem;
    }

    .sample-card {
        background: rgba(9, 11, 14, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.55rem;
        text-align: center;
        margin-bottom: 0.55rem;
    }

    .cm-table {
        width: 100%;
        border-collapse: collapse;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
    }

    .cm-table th, .cm-table td {
        border: 1px solid rgba(148, 163, 184, 0.12);
        padding: 0.45rem 0.25rem;
        text-align: center;
    }

    .cm-table th {
        color: #9CA3AF;
        background: rgba(9, 11, 14, 0.85);
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        padding: 0.45rem 0.95rem;
        border-radius: 8px;
    }
</style>
""",
    unsafe_allow_html=True,
)


LIVE_CANVAS_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600&display=swap');
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    background: transparent;
    color: #E5E7EB;
    font-family: 'Inter', system-ui, sans-serif;
  }
  .shell {
    display: grid;
    grid-template-columns: 310px 1fr;
    gap: 18px;
    background: rgba(15, 19, 25, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 18px;
  }
  @media (max-width: 820px) {
    .shell { grid-template-columns: 1fr; }
  }
  .kicker {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #F59E0B;
    margin-bottom: 4px;
  }
  .hdr {
    font-family: 'Syne', system-ui, sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: #F9FAFB;
    margin-bottom: 12px;
  }
  .pad-wrap {
    position: relative;
    width: 264px;
    height: 264px;
    margin: 0 auto;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(245, 158, 11, 0.45);
    background: #000;
    box-shadow: 0 0 28px rgba(245, 158, 11, 0.08);
  }
  #drawCanvas {
    display: block;
    width: 264px;
    height: 264px;
    cursor: crosshair;
    touch-action: none;
  }
  .reticle {
    position: absolute;
    inset: 30px;
    border: 1px dashed rgba(245, 158, 11, 0.25);
    border-radius: 6px;
    pointer-events: none;
  }
  .cross-h, .cross-v {
    position: absolute;
    background: rgba(148, 163, 184, 0.12);
    pointer-events: none;
  }
  .cross-h { left: 0; right: 0; top: 50%; height: 1px; }
  .cross-v { top: 0; bottom: 0; left: 50%; width: 1px; }
  .controls {
    margin-top: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .slider-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: #9CA3AF;
    font-family: 'JetBrains Mono', monospace;
  }
  input[type="range"] {
    width: 145px;
    accent-color: #F59E0B;
  }
  .btn-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1.2fr;
    gap: 8px;
  }
  button {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    border-radius: 8px;
    padding: 8px 10px;
    cursor: pointer;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: #11151C;
    color: #E5E7EB;
    transition: all 0.15s ease;
  }
  button:hover {
    border-color: #F59E0B;
    color: #FCD34D;
  }
  .btn-clear:hover {
    border-color: #FB7185;
    color: #FDA4AF;
  }
  .btn-save {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.45);
    color: #FCD34D;
  }
  .right-grid {
    display: grid;
    grid-template-columns: 185px 1fr;
    gap: 14px;
    align-items: stretch;
  }
  @media (max-width: 980px) {
    .right-grid { grid-template-columns: 1fr; }
  }
  .box {
    background: rgba(9, 11, 14, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 12px;
  }
  .pred-box {
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .pred-digit {
    font-family: 'Syne', sans-serif;
    font-size: 64px;
    font-weight: 800;
    line-height: 1;
    color: #F59E0B;
    margin: 4px 0;
  }
  .pred-conf {
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    color: #E5E7EB;
  }
  .badge {
    margin: 10px auto 0;
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #9CA3AF;
    background: rgba(148, 163, 184, 0.08);
  }
  .badge.agree {
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.13);
    border-color: rgba(52, 211, 153, 0.35);
  }
  .badge.split {
    color: #FCD34D;
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.4);
  }
  .top3-row {
    display: grid;
    grid-template-columns: 28px 1fr 48px;
    gap: 8px;
    align-items: center;
    margin-bottom: 9px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
  }
  .bar-bg {
    height: 10px;
    border-radius: 99px;
    background: #1B222C;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.12s ease;
  }
  .bottom-row {
    display: grid;
    grid-template-columns: 160px 1fr;
    gap: 14px;
    margin-top: 14px;
  }
  #tensorCanvas {
    display: block;
    width: 128px;
    height: 128px;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    margin: 6px auto 0;
    background: #090B0E;
  }
  .spec-wrap {
    display: grid;
    grid-template-columns: repeat(10, 1fr);
    gap: 6px;
    align-items: end;
    height: 122px;
    padding-top: 10px;
  }
  .spec-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    height: 100%;
    justify-content: flex-end;
    gap: 4px;
  }
  .spec-bar {
    width: 100%;
    min-height: 3px;
    border-radius: 4px 4px 2px 2px;
    background: #27303F;
    transition: height 0.12s ease, background 0.12s ease;
  }
  .spec-lbl {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #9CA3AF;
  }
  .hint {
    font-size: 11.5px;
    color: #6B7280;
    text-align: center;
    margin-top: 8px;
  }
</style>
</head>
<body>
<div class="shell">
  <div>
    <div class="kicker">01 · Optical Capture</div>
    <div class="hdr">Draw a Digit (0–9)</div>
    <div class="pad-wrap">
      <canvas id="drawCanvas" width="240" height="240"></canvas>
      <div class="reticle"></div>
      <div class="cross-h"></div>
      <div class="cross-v"></div>
    </div>
    <div class="controls">
      <div class="slider-row">
        <span>Brush Stroke: <b id="brushVal" style="color:#FCD34D;">22px</b></span>
        <input id="brushSlider" type="range" min="14" max="32" step="2" value="22" />
      </div>
      <div class="btn-row">
        <button id="undoBtn" type="button">Undo</button>
        <button id="clearBtn" class="btn-clear" type="button">Clear</button>
        <button id="saveBtn" class="btn-save" type="button">Save PNG</button>
      </div>
      <div class="hint">In-browser MLP (96→48→10) + Softmax inference</div>
    </div>
  </div>

  <div>
    <div class="kicker">02 · Real-Time Inference</div>
    <div class="hdr">Live Neural Prediction &amp; Dual-Engine Consensus</div>
    <div class="right-grid">
      <div class="box pred-box">
        <div class="kicker" style="color:#9CA3AF;">Predicted Digit</div>
        <div id="predDigit" class="pred-digit">—</div>
        <div id="predConf" class="pred-conf">Waiting for stroke</div>
        <div id="consensusBadge" class="badge">DUAL-ENGINE IDLE</div>
      </div>

      <div class="box" style="display:flex; flex-direction:column; justify-content:center;">
        <div class="kicker" style="margin-bottom:10px;">Top-3 Neural Probabilities</div>
        <div id="top3">
          <div class="top3-row"><span style="color:#9CA3AF;">—</span><div class="bar-bg"><div class="bar-fill" style="width:0%"></div></div><span style="text-align:right; color:#6B7280;">0.0%</span></div>
          <div class="top3-row"><span style="color:#9CA3AF;">—</span><div class="bar-bg"><div class="bar-fill" style="width:0%"></div></div><span style="text-align:right; color:#6B7280;">0.0%</span></div>
          <div class="top3-row"><span style="color:#9CA3AF;">—</span><div class="bar-bg"><div class="bar-fill" style="width:0%"></div></div><span style="text-align:right; color:#6B7280;">0.0%</span></div>
        </div>
        <div id="lrSub" style="font-family:'JetBrains Mono', monospace; font-size:11px; color:#6B7280; margin-top:6px;">
          Linear Softmax runner-up check activates on draw.
        </div>
      </div>
    </div>

    <div class="bottom-row">
      <div class="box" style="text-align:center;">
        <div class="kicker" style="color:#38BDF8;">8×8 Tensor Feed</div>
        <canvas id="tensorCanvas" width="128" height="128"></canvas>
      </div>

      <div class="box">
        <div class="kicker" style="color:#38BDF8;">Live Class Probability Spectrum (0–9)</div>
        <div id="spectrum" class="spec-wrap"></div>
      </div>
    </div>
  </div>
</div>

<script>
const WEIGHTS = __WEIGHTS_JSON__;

const drawCanvas = document.getElementById("drawCanvas");
const ctx = drawCanvas.getContext("2d", { willReadFrequently: true });
const tensorCanvas = document.getElementById("tensorCanvas");
const tCtx = tensorCanvas.getContext("2d");

const brushSlider = document.getElementById("brushSlider");
const brushVal = document.getElementById("brushVal");
const undoBtn = document.getElementById("undoBtn");
const clearBtn = document.getElementById("clearBtn");
const saveBtn = document.getElementById("saveBtn");

const predDigitEl = document.getElementById("predDigit");
const predConfEl = document.getElementById("predConf");
const consensusBadgeEl = document.getElementById("consensusBadge");
const top3El = document.getElementById("top3");
const lrSubEl = document.getElementById("lrSub");
const spectrumEl = document.getElementById("spectrum");

const specBars = [];
const specLbls = [];
for (let d = 0; d < 10; d++) {
  const col = document.createElement("div");
  col.className = "spec-col";
  const bar = document.createElement("div");
  bar.className = "spec-bar";
  bar.style.height = "3px";
  const lbl = document.createElement("div");
  lbl.className = "spec-lbl";
  lbl.textContent = String(d);
  col.appendChild(bar);
  col.appendChild(lbl);
  spectrumEl.appendChild(col);
  specBars.push(bar);
  specLbls.push(lbl);
}

let brushSize = parseInt(brushSlider.value, 10);
let isDrawing = false;
let lastPt = null;
let undoStack = [];
let inferScheduled = false;

function initCanvas() {
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  renderTensor(new Array(64).fill(0));
}

function getPointerPos(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (drawCanvas.width / rect.width),
    y: (e.clientY - rect.top) * (drawCanvas.height / rect.height),
  };
}

function saveUndo() {
  if (undoStack.length >= 20) undoStack.shift();
  undoStack.push(ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));
}

drawCanvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  saveUndo();
  isDrawing = true;
  try { drawCanvas.setPointerCapture(e.pointerId); } catch (_) {}
  const pt = getPointerPos(e);
  lastPt = pt;
  ctx.fillStyle = "#FFFFFF";
  ctx.beginPath();
  ctx.arc(pt.x, pt.y, brushSize / 2, 0, Math.PI * 2);
  ctx.fill();
  schedulePredict();
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!isDrawing || !lastPt) return;
  e.preventDefault();
  const pt = getPointerPos(e);
  ctx.strokeStyle = "#FFFFFF";
  ctx.lineWidth = brushSize;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(lastPt.x, lastPt.y);
  ctx.lineTo(pt.x, pt.y);
  ctx.stroke();
  lastPt = pt;
  schedulePredict();
});

function stopDraw() {
  if (!isDrawing) return;
  isDrawing = false;
  lastPt = null;
  runInference();
}

drawCanvas.addEventListener("pointerup", stopDraw);
drawCanvas.addEventListener("pointercancel", stopDraw);
drawCanvas.addEventListener("pointerleave", stopDraw);

brushSlider.addEventListener("input", () => {
  brushSize = parseInt(brushSlider.value, 10);
  brushVal.textContent = brushSize + "px";
});

undoBtn.addEventListener("click", () => {
  if (undoStack.length === 0) return;
  const prev = undoStack.pop();
  ctx.putImageData(prev, 0, 0);
  runInference();
});

clearBtn.addEventListener("click", () => {
  undoStack = [];
  initCanvas();
  resetUI();
});

saveBtn.addEventListener("click", () => {
  try {
    const link = document.createElement("a");
    link.download = "inklens_digit.png";
    link.href = drawCanvas.toDataURL("image/png");
    link.click();
  } catch (_) {}
});

function schedulePredict() {
  if (inferScheduled) return;
  inferScheduled = true;
  requestAnimationFrame(() => {
    inferScheduled = false;
    runInference();
  });
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - maxVal);
    sum += exps[i];
  }
  return exps.map((v) => v / sum);
}

function forwardMLP(x) {
  const coefs = WEIGHTS.mlp.coefs;
  const ints = WEIGHTS.mlp.intercepts;
  let cur = x;
  for (let l = 0; l < coefs.length; l++) {
    const W = coefs[l];
    const b = ints[l];
    const next = new Array(b.length);
    const isLast = l === coefs.length - 1;
    for (let j = 0; j < b.length; j++) {
      let s = b[j];
      for (let i = 0; i < cur.length; i++) {
        s += cur[i] * W[i][j];
      }
      next[j] = isLast ? s : (s > 0 ? s : 0);
    }
    cur = next;
  }
  return softmax(cur);
}

function forwardLogReg(x) {
  const C = WEIGHTS.logreg.coef;
  const b = WEIGHTS.logreg.intercept;
  const logits = new Array(b.length);
  for (let k = 0; k < b.length; k++) {
    let s = b[k];
    const row = C[k];
    for (let i = 0; i < x.length; i++) {
      s += x[i] * row[i];
    }
    logits[k] = s;
  }
  return softmax(logits);
}

function preprocessCanvas() {
  const W = drawCanvas.width;
  const H = drawCanvas.height;
  const data = ctx.getImageData(0, 0, W, H).data;

  let minX = W, maxX = -1, minY = H, maxY = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (data[(y * W + x) * 4] > 20) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const side = Math.max(20, Math.round(Math.max(bw, bh) * 1.28));

  const sq = document.createElement("canvas");
  sq.width = side;
  sq.height = side;
  const sqCtx = sq.getContext("2d");
  sqCtx.fillStyle = "#000000";
  sqCtx.fillRect(0, 0, side, side);
  sqCtx.drawImage(
    drawCanvas,
    minX, minY, bw, bh,
    Math.round((side - bw) / 2), Math.round((side - bh) / 2), bw, bh
  );

  const small = document.createElement("canvas");
  small.width = 8;
  small.height = 8;
  const sCtx = small.getContext("2d");
  sCtx.fillStyle = "#000000";
  sCtx.fillRect(0, 0, 8, 8);
  sCtx.imageSmoothingEnabled = true;
  sCtx.imageSmoothingQuality = "high";
  sCtx.drawImage(sq, 0, 0, 8, 8);

  const sd = sCtx.getImageData(0, 0, 8, 8).data;
  const vec = new Array(64);
  let maxV = 0;
  for (let i = 0; i < 64; i++) {
    const v = sd[i * 4] / 255.0;
    vec[i] = v;
    if (v > maxV) maxV = v;
  }
  if (maxV > 0.05) {
    for (let i = 0; i < 64; i++) vec[i] = vec[i] / maxV;
  }
  return vec;
}

function renderTensor(vec) {
  const cell = 16;
  tCtx.fillStyle = "#090B0E";
  tCtx.fillRect(0, 0, 128, 128);
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const v = Math.max(0, Math.min(1, vec[r * 8 + c] || 0));
      let R, G, B;
      if (v < 0.5) {
        const t = v * 2;
        R = Math.round(15 + t * (217 - 15));
        G = Math.round(19 + t * (119 - 19));
        B = Math.round(25 + t * (6 - 25));
      } else {
        const t = (v - 0.5) * 2;
        R = Math.round(217 + t * (254 - 217));
        G = Math.round(119 + t * (243 - 119));
        B = Math.round(6 + t * (199 - 6));
      }
      tCtx.fillStyle = `rgb(${R},${G},${B})`;
      tCtx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
    }
  }
}

function resetUI() {
  predDigitEl.textContent = "—";
  predConfEl.textContent = "Waiting for stroke";
  consensusBadgeEl.className = "badge";
  consensusBadgeEl.textContent = "DUAL-ENGINE IDLE";
  lrSubEl.textContent = "Linear Softmax runner-up check activates on draw.";
  top3El.innerHTML = [0, 1, 2].map(() =>
    `<div class="top3-row"><span style="color:#9CA3AF;">—</span><div class="bar-bg"><div class="bar-fill" style="width:0%"></div></div><span style="text-align:right; color:#6B7280;">0.0%</span></div>`
  ).join("");
  for (let d = 0; d < 10; d++) {
    specBars[d].style.height = "3px";
    specBars[d].style.background = "#27303F";
    specLbls[d].style.color = "#9CA3AF";
  }
}

function runInference() {
  const vec = preprocessCanvas();
  if (!vec) {
    renderTensor(new Array(64).fill(0));
    resetUI();
    return;
  }
  renderTensor(vec);

  const mlpProbs = forwardMLP(vec);
  const lrProbs = forwardLogReg(vec);

  const ranked = mlpProbs.map((p, d) => ({ d, p })).sort((a, b) => b.p - a.p);
  const mlpTop = ranked[0].d;
  const mlpConf = ranked[0].p * 100;

  let lrTop = 0;
  for (let i = 1; i < 10; i++) {
    if (lrProbs[i] > lrProbs[lrTop]) lrTop = i;
  }
  const lrConf = lrProbs[lrTop] * 100;

  predDigitEl.textContent = String(mlpTop);
  predConfEl.textContent = `${mlpConf.toFixed(1)}% neural confidence`;

  if (mlpTop === lrTop) {
    consensusBadgeEl.className = "badge agree";
    consensusBadgeEl.textContent = "CONSENSUS · AGREE";
  } else {
    consensusBadgeEl.className = "badge split";
    consensusBadgeEl.textContent = `SPLIT · MLP ${mlpTop} vs LR ${lrTop}`;
  }

  lrSubEl.textContent = `Logistic Softmax predicts ${lrTop} (${lrConf.toFixed(1)}%)`;

  const colors = ["#F59E0B", "#38BDF8", "#64748B"];
  top3El.innerHTML = ranked.slice(0, 3).map((item, idx) => {
    const pct = item.p * 100;
    return `
      <div class="top3-row">
        <span style="color:${colors[idx]}; font-weight:700;">${item.d}</span>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%; background:${colors[idx]};"></div></div>
        <span style="text-align:right; color:#E5E7EB;">${pct.toFixed(1)}%</span>
      </div>`;
  }).join("");

  for (let d = 0; d < 10; d++) {
    const px = Math.max(3, Math.round(mlpProbs[d] * 92));
    specBars[d].style.height = px + "px";
    specBars[d].style.background = d === mlpTop ? "#F59E0B" : "#2D3748";
    specLbls[d].style.color = d === mlpTop ? "#FCD34D" : "#9CA3AF";
  }
}

initCanvas();
</script>
</body>
</html>
"""


@st.cache_resource
def load_bundle():
    return train_digit_bundle(seed=42)


def array_to_b64_png(arr_2d: np.ndarray, size: int = 88) -> str:
    arr_u8 = np.clip(arr_2d * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr_u8).resize((size, size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_confusion_matrix_html(cm: np.ndarray) -> str:
    row_max = np.maximum(cm.max(), 1)
    header_cells = "".join(f"<th>P{c}</th>" for c in range(10))
    body_rows = []
    for r in range(10):
        cells = [f"<th>T{r}</th>"]
        for c in range(10):
            val = int(cm[r, c])
            if val == 0:
                bg = "rgba(15, 19, 25, 0.55)"
                fg = "#374151"
            elif r == c:
                alpha = 0.2 + 0.65 * (val / row_max)
                bg = f"rgba(245, 158, 11, {alpha:.2f})"
                fg = "#FFFBEB"
            else:
                alpha = min(0.75, 0.22 + 0.14 * val)
                bg = f"rgba(244, 63, 94, {alpha:.2f})"
                fg = "#FFE4E6"
            cells.append(f'<td style="background:{bg}; color:{fg}; font-weight:{700 if r == c else 500};">{val}</td>')
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    return f"""
    <table class="cm-table">
      <thead><tr><th>True \\ Pred</th>{header_cells}</tr></thead>
      <tbody>{''.join(body_rows)}</tbody>
    </table>
    """


bundle = load_bundle()
model_names = list(bundle["models"].keys())
best_row = bundle["results"].iloc[0]

st.markdown(
    """
<div class="ink-header">
  <div>
    <h1 class="ink-title">Ink<span>Lens</span> Vision</h1>
    <div class="ink-sub">Live handwritten digit studio · in-browser neural canvas, 5-model consensus lab &amp; error analysis</div>
  </div>
  <div class="ink-badge">CodeAlpha · ML Task 3</div>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Top Holdout Accuracy", f"{best_row['Accuracy']:.2f}%", best_row["Model"])
k2.metric("Trained Samples", f"{bundle['n_train_aug']:,}", f"from {bundle['n_train_raw']:,} real + aug")
k3.metric("Untouched Test Set", f"{bundle['n_test']} digits", "Stratified 20% split")
k4.metric("Ensemble Classifiers", f"{len(model_names)} models", "MLP · SVM · RF · KNN · LR")

st.write("")
tab_draw, tab_upload, tab_errors, tab_bench = st.tabs(
    [
        "Live Draw Studio",
        "Image Upload & Consensus",
        "Holdout & Error Lab",
        "Model Benchmarks",
    ]
)

with tab_draw:
    weights_json = json.dumps(bundle["browser_weights"])
    canvas_html = LIVE_CANVAS_HTML.replace("__WEIGHTS_JSON__", weights_json)
    components.html(canvas_html, height=520, scrolling=False)
    st.caption(
        "Tip: Click **Save PNG** inside the pad to test your exact drawing across all 5 Python classifiers (including **SVM** and **Random Forest**) in the **Image Upload & Consensus** tab."
    )

with tab_upload:
    left, right = st.columns([1.05, 1.25], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="kicker">01 · Image Ingestion</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-hdr">Upload Handwritten Digit</div>', unsafe_allow_html=True)
            up_file = st.file_uploader("Upload PNG / JPG image", type=["png", "jpg", "jpeg"])
            invert_mode = st.radio(
                "Background Handling",
                ["Auto", "Force Invert", "Keep As-Is"],
                horizontal=True,
                help="Auto detects white paper photos and inverts them to match the model's dark background.",
            )

            sample_choice = None
            if up_file is None:
                st.caption("No file uploaded yet — pick a real holdout digit to preview the 5-model consensus lab:")
                sample_choice = st.slider("Holdout Sample Index", 0, bundle["n_test"] - 1, 14)

    flat_64 = None
    img_8x8 = None
    preview_orig = None
    cleaned_sq = None
    true_label_note = None

    if up_file is not None:
        raw_img = Image.open(up_file)
        preview_orig = raw_img.convert("RGB")
        prep = preprocess_uploaded_image(raw_img, invert_mode=invert_mode)
        if prep is None:
            st.warning("Could not detect a clear digit stroke. Try **Force Invert** or higher contrast.")
        else:
            flat_64, img_8x8, cleaned_sq = prep
    elif sample_choice is not None:
        flat_64 = bundle["X_test"][sample_choice]
        img_8x8 = flat_64.reshape(8, 8)
        true_label_note = int(bundle["y_test"][sample_choice])
        cleaned_sq = np.clip(img_8x8 * 255.0, 0, 255).astype(np.uint8)

    with left:
        if img_8x8 is not None:
            with st.container(border=True):
                st.markdown('<div class="kicker">Preprocessing Pipeline</div>', unsafe_allow_html=True)
                p_cols = st.columns(3 if preview_orig is not None else 2)
                idx = 0
                if preview_orig is not None:
                    p_cols[idx].image(preview_orig, caption="Original", width=110)
                    idx += 1
                p_cols[idx].image(cleaned_sq, caption="Centered Crop", width=110)
                idx += 1
                p_cols[idx].markdown(
                    f'<div style="text-align:center;"><img src="data:image/png;base64,{array_to_b64_png(img_8x8, 108)}" style="border-radius:6px; border:1px solid rgba(245,158,11,0.4); image-rendering:pixelated;"/><div style="font-size:0.78rem; color:#9CA3AF; margin-top:4px;">8×8 Tensor</div></div>',
                    unsafe_allow_html=True,
                )

    with right:
        with st.container(border=True):
            st.markdown('<div class="kicker">02 · 5-Model Majority Vote</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-hdr">Consensus Classification Report</div>', unsafe_allow_html=True)

            if flat_64 is not None:
                res = predict_all_models(bundle, flat_64)
                extra = f" · Ground truth: <b>{true_label_note}</b>" if true_label_note is not None else ""
                st.markdown(
                    f"""
                    <div class="consensus-card">
                      <div class="kicker" style="color:#9CA3AF;">Ensemble Prediction{extra}</div>
                      <div class="big-digit">{res['consensus_digit']}</div>
                      <div class="pill-agree">{res['agree_count']}/{res['total_models']} Models Agree</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                table_df = pd.DataFrame(
                    [
                        {
                            "Classifier": r["Model"],
                            "Predicted Digit": r["Prediction"],
                            "Confidence (%)": r["Confidence (%)"],
                        }
                        for r in res["rows"]
                    ]
                )
                st.dataframe(table_df, hide_index=True, use_container_width=True)

                st.caption("Average Ensemble Probability Distribution (0–9)")
                prob_df = pd.DataFrame({"Digit": [str(i) for i in range(10)], "Probability (%)": np.round(res["avg_probs"] * 100.0, 1)})
                st.bar_chart(prob_df.set_index("Digit"), height=170)

with tab_errors:
    with st.container(border=True):
        st.markdown('<div class="kicker">Error Analysis</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-hdr">Hard Misclassified Holdout Digits</div>', unsafe_allow_html=True)
        inspect_model = st.selectbox("Inspect errors made by:", model_names, key="err_model")
        errors = get_error_cases(bundle, inspect_model, limit=12)

        if not errors:
            st.success(f"{inspect_model} classified every single test image correctly!")
        else:
            st.caption(
                f"Showing **{len(errors)}** highest-confidence mistakes by **{inspect_model}** on the untouched **{bundle['n_test']}-digit** holdout split."
            )
            e_cols = st.columns(4)
            for i, case in enumerate(errors):
                b64 = array_to_b64_png(case["img_8x8"], 84)
                with e_cols[i % 4]:
                    st.markdown(
                        f"""
                        <div class="err-card">
                          <img src="data:image/png;base64,{b64}" style="border-radius:6px; border:1px solid rgba(244,63,94,0.45); image-rendering:pixelated;" />
                          <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; margin-top:6px;">
                            True <b style="color:#6EE7B7;">{case['true_label']}</b> · Pred <b style="color:#FDA4AF;">{case['pred_label']}</b>
                          </div>
                          <div style="font-size:0.72rem; color:#9CA3AF;">{case['confidence']}% conf · idx #{case['test_idx']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.write("")
    with st.container(border=True):
        st.markdown('<div class="kicker">Dataset Gallery</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-hdr">Sample UCI Handwritten Digits (0–9)</div>', unsafe_allow_html=True)
        g_cols = st.columns(5)
        for d in range(10):
            idx_matches = np.where(bundle["y_test"] == d)[0]
            img = bundle["X_test"][idx_matches[0]].reshape(8, 8)
            b64 = array_to_b64_png(img, 76)
            with g_cols[d % 5]:
                st.markdown(
                    f"""
                    <div class="sample-card">
                      <img src="data:image/png;base64,{b64}" style="border-radius:6px; border:1px solid rgba(148,163,184,0.22); image-rendering:pixelated;" />
                      <div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#FCD34D; margin-top:5px;">Label: {d}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

with tab_bench:
    b_left, b_right = st.columns([1.05, 1.25], gap="large")
    with b_left:
        with st.container(border=True):
            st.markdown('<div class="kicker">Holdout Metrics</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-hdr">5-Model Benchmark Comparison</div>', unsafe_allow_html=True)
            st.dataframe(bundle["results"], hide_index=True, use_container_width=True)

            cm_model = st.selectbox("Select Model for Breakdown", model_names, key="cm_model")
            f1_vals = bundle["per_class_f1"][cm_model]
            f1_df = pd.DataFrame({"Digit": [str(i) for i in range(10)], "F1 (%)": f1_vals})
            st.caption(f"Per-Digit F1 Score (%) · {cm_model}")
            st.bar_chart(f1_df.set_index("Digit"), height=200)

    with b_right:
        with st.container(border=True):
            st.markdown('<div class="kicker">Class Diagnostics</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="card-hdr">Confusion Matrix · {cm_model}</div>', unsafe_allow_html=True)
            st.markdown(
                render_confusion_matrix_html(bundle["conf_matrices"][cm_model]),
                unsafe_allow_html=True,
            )
            st.caption("Rows = True Label (`T0–T9`), Columns = Predicted Label (`P0–P9`). Amber diagonal = correct; Rose = misclassified.")