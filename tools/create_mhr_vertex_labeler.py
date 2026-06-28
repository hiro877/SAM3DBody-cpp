#!/usr/bin/env python3
"""Create a self-contained browser tool for manually labeling MHR vertices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


LABELS = [
    ("right_upper_arm_root_section", [70, 230, 110], "右肩側の断面。長軸の始点を作る頂点群。"),
    ("right_upper_arm_tip_section", [120, 255, 150], "右肘側の断面。長軸の終点を作る頂点群。"),
    ("right_upper_arm_front_surface", [40, 170, 255], "胸・顔と同じ方向を向く右上腕の表面。"),
    ("right_upper_arm_back_surface", [40, 90, 210], "背中側を向く右上腕の表面。"),
    ("right_upper_arm_up_surface", [255, 230, 80], "頭側・上方向を向く右上腕の表面。"),
    ("right_upper_arm_down_surface", [255, 165, 70], "足側・下方向を向く右上腕の表面。"),
    ("right_lower_arm_root_section", [150, 245, 170], "右肘側の断面。右前腕の長軸の始点。"),
    ("right_lower_arm_tip_section", [190, 255, 205], "右手首側の断面。右前腕の長軸の終点。"),
    ("right_lower_arm_front_surface", [80, 200, 255], "胸・顔と同じ方向を向く右前腕の表面。"),
    ("right_lower_arm_back_surface", [70, 120, 220], "背中側を向く右前腕の表面。"),
    ("right_lower_arm_up_surface", [255, 210, 80], "頭側・手の甲側に近い右前腕の表面。"),
    ("right_lower_arm_down_surface", [255, 180, 80], "足側・掌側に近い右前腕の表面。"),
    ("left_upper_arm_root_section", [255, 90, 90], "左肩側の断面。長軸の始点を作る頂点群。"),
    ("left_upper_arm_tip_section", [255, 135, 135], "左肘側の断面。長軸の終点を作る頂点群。"),
    ("left_upper_arm_front_surface", [80, 170, 255], "胸・顔と同じ方向を向く左上腕の表面。"),
    ("left_upper_arm_back_surface", [75, 100, 220], "背中側を向く左上腕の表面。"),
    ("left_upper_arm_up_surface", [255, 230, 80], "頭側・上方向を向く左上腕の表面。"),
    ("left_upper_arm_down_surface", [255, 165, 80], "足側・下方向を向く左上腕の表面。"),
    ("left_lower_arm_root_section", [255, 150, 150], "左肘側の断面。左前腕の長軸の始点。"),
    ("left_lower_arm_tip_section", [255, 200, 200], "左手首側の断面。左前腕の長軸の終点。"),
    ("left_lower_arm_front_surface", [110, 210, 255], "胸・顔と同じ方向を向く左前腕の表面。"),
    ("left_lower_arm_back_surface", [85, 125, 225], "背中側を向く左前腕の表面。"),
    ("left_lower_arm_up_surface", [255, 215, 90], "頭側・手の甲側に近い左前腕の表面。"),
    ("left_lower_arm_down_surface", [255, 185, 90], "足側・掌側に近い左前腕の表面。"),
    ("torso_root_section", [80, 120, 255], "骨盤・腰側の断面。胴体長軸の始点を作る頂点群。"),
    ("torso_tip_section", [120, 160, 255], "胸・肩側の断面。胴体長軸の終点を作る頂点群。"),
    ("torso_front_surface", [80, 210, 255], "胸・腹側の表面。胴体が向く前方向を作る頂点群。"),
    ("torso_back_surface", [60, 95, 210], "背中側の表面。frontとの対で前後方向を作る。"),
    ("torso_left_surface", [185, 130, 255], "本人から見て左脇・左体側。左右方向を作る頂点群。"),
    ("torso_right_surface", [125, 205, 255], "本人から見て右脇・右体側。左右方向を作る頂点群。"),
    ("right_upper_leg_root_section", [255, 145, 55], "右股関節側の断面。右太もも長軸の始点。"),
    ("right_upper_leg_tip_section", [255, 175, 95], "右膝側の断面。右太もも長軸の終点。"),
    ("right_upper_leg_front_surface", [255, 205, 80], "右太ももの前側表面。"),
    ("right_upper_leg_back_surface", [180, 115, 55], "右太ももの後ろ側表面。"),
    ("right_upper_leg_left_surface", [255, 235, 120], "本人から見た右太ももの左側面。"),
    ("right_upper_leg_right_surface", [255, 115, 60], "本人から見た右太ももの右側面。"),
    ("right_lower_leg_root_section", [255, 190, 125], "右膝側の断面。右すね長軸の始点。"),
    ("right_lower_leg_tip_section", [255, 215, 155], "右足首側の断面。右すね長軸の終点。"),
    ("right_lower_leg_front_surface", [255, 230, 130], "右すねの前側表面。"),
    ("right_lower_leg_back_surface", [190, 135, 80], "右ふくらはぎ側の表面。"),
    ("right_lower_leg_left_surface", [255, 245, 165], "本人から見た右すねの左側面。"),
    ("right_lower_leg_right_surface", [255, 160, 105], "本人から見た右すねの右側面。"),
    ("left_upper_leg_root_section", [175, 105, 255], "左股関節側の断面。左太もも長軸の始点。"),
    ("left_upper_leg_tip_section", [200, 145, 255], "左膝側の断面。左太もも長軸の終点。"),
    ("left_upper_leg_front_surface", [220, 190, 255], "左太ももの前側表面。"),
    ("left_upper_leg_back_surface", [120, 80, 190], "左太ももの後ろ側表面。"),
    ("left_upper_leg_left_surface", [235, 215, 255], "本人から見た左太ももの左側面。"),
    ("left_upper_leg_right_surface", [170, 115, 255], "本人から見た左太ももの右側面。"),
    ("left_lower_leg_root_section", [215, 175, 255], "左膝側の断面。左すね長軸の始点。"),
    ("left_lower_leg_tip_section", [230, 200, 255], "左足首側の断面。左すね長軸の終点。"),
    ("left_lower_leg_front_surface", [235, 220, 255], "左すねの前側表面。"),
    ("left_lower_leg_back_surface", [145, 100, 205], "左ふくらはぎ側の表面。"),
    ("left_lower_leg_left_surface", [245, 235, 255], "本人から見た左すねの左側面。"),
    ("left_lower_leg_right_surface", [190, 145, 255], "本人から見た左すねの右側面。"),
    ("head_center", [255, 216, 96], "頭部中心の補助点。中心位置の確認用。"),
    ("head_front_surface", [255, 120, 80], "顔面側。顔が向く方向を決める頂点群。"),
    ("head_back_surface", [160, 95, 70], "後頭部側。frontとの対で前後軸を作る。"),
    ("head_left_surface", [180, 120, 255], "本人から見て左側頭部。"),
    ("head_right_surface", [120, 180, 255], "本人から見て右側頭部。"),
    ("head_top_surface", [255, 255, 120], "頭頂部。頭の上方向を決める頂点群。"),
]


HTML = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>MHR Vertex Labeler</title>
<style>
html, body {{ margin: 0; height: 100%; background: #181818; color: #eee; font-family: sans-serif; overflow: hidden; }}
canvas {{ display: block; width: 100vw; height: 100vh; }}
#panel {{ position: fixed; left: 10px; top: 10px; bottom: 10px; width: 360px; overflow: auto; z-index: 2; background: rgba(22,22,22,.92); padding: 12px; box-sizing: border-box; border: 1px solid #444; }}
#rightPanel {{ position: fixed; right: 10px; top: 10px; bottom: 10px; width: 320px; overflow: auto; z-index: 2; background: rgba(22,22,22,.88); padding: 12px; box-sizing: border-box; border: 1px solid #444; }}
label {{ display: block; margin: 8px 0 4px; font-size: 13px; }}
select, input, button, textarea {{ background: #2a2a2a; color: #eee; border: 1px solid #555; padding: 6px; box-sizing: border-box; }}
select, textarea {{ width: 100%; }}
button {{ margin: 4px 4px 4px 0; cursor: pointer; }}
textarea {{ height: 180px; font-family: ui-monospace, Consolas, monospace; font-size: 12px; }}
.row {{ display: flex; gap: 8px; align-items: center; margin: 4px 0; font-size: 13px; }}
.swatch {{ width: 14px; height: 14px; border: 1px solid #777; flex: 0 0 auto; }}
.small {{ color: #bbb; font-size: 12px; line-height: 1.45; }}
.help {{ color: #ddd; font-size: 12px; line-height: 1.45; background: #202020; border: 1px solid #3c3c3c; padding: 8px; margin-top: 6px; }}
.kv {{ display: grid; grid-template-columns: 96px 1fr; gap: 4px; font-size: 13px; margin: 8px 0; }}
.danger {{ color: #ffb0b0; }}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="panel">
  <label>現在のラベル</label>
  <select id="labelSelect"></select>
  <div id="labelHelp" class="help"></div>

  <label>操作モード</label>
  <select id="modeSelect">
    <option value="assign">クリックで割り当て</option>
    <option value="erase">クリックで解除</option>
    <option value="inspect">クリックでIndex確認のみ</option>
  </select>

  <label>ブラシ半径 <span id="brushText"></span></label>
  <input id="brushRange" type="range" min="0" max="36" value="8">

  <label>表示</label>
  <select id="viewSelect">
    <option value="all">全ラベル表示</option>
    <option value="current">現在ラベルのみ強調</option>
    <option value="none">未ラベル確認</option>
  </select>

  <div>
    <button id="undoBtn">Undo</button>
    <button id="resetViewBtn">Reset View</button>
    <button id="clearCurrentBtn">現在ラベルを全削除</button>
  </div>

  <div class="kv">
    <div>Hover</div><div id="hoverText">-</div>
    <div>Selected</div><div id="selectedText">-</div>
    <div>Assigned</div><div id="assignedText">0 / 0</div>
  </div>

  <p class="small">
    左ドラッグ: 回転 / 中クリックドラッグ: 平行移動 / ホイール: ズーム。
    クリック位置に最も近い頂点を中心に、ブラシ半径内の頂点をラベル付けします。
    sectionは断面、surfaceは面方向、root->tipは長軸を作るためのラベルです。
  </p>

  <label>Export / Import JSON</label>
  <textarea id="jsonText"></textarea>
  <div>
    <button id="exportBtn">Export</button>
    <button id="downloadBtn">Download JSON</button>
    <button id="importBtn">Import</button>
  </div>
  <p class="small danger">Importは現在のラベル状態を置き換えます。</p>
</div>
<div id="rightPanel">
  <div id="counts"></div>
</div>
<script>
const positions = new Float32Array({positions});
const rawPositions = {raw_positions};
const labelDefs = {label_defs};
const vertexCount = positions.length / 3;
const assigned = new Int16Array(vertexCount);
assigned.fill(-1);
const history = [];

const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl");
if (!gl) alert("WebGL is not available.");

const vs = `
attribute vec3 aPosition;
attribute vec3 aColor;
uniform mat4 uMatrix;
uniform float uPointSize;
varying vec3 vColor;
void main() {{
  gl_Position = uMatrix * vec4(aPosition, 1.0);
  gl_PointSize = uPointSize;
  vColor = aColor;
}}`;
const fs = `
precision mediump float;
varying vec3 vColor;
void main() {{
  vec2 d = gl_PointCoord - vec2(0.5);
  if (dot(d, d) > 0.25) discard;
  gl_FragColor = vec4(vColor, 1.0);
}}`;
function compile(type, src) {{
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
  return sh;
}}
const program = gl.createProgram();
gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(program);
gl.useProgram(program);

const posBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
const colorBuffer = gl.createBuffer();
const colorData = new Float32Array(vertexCount * 3);
const aPosition = gl.getAttribLocation(program, "aPosition");
const aColor = gl.getAttribLocation(program, "aColor");
const uMatrix = gl.getUniformLocation(program, "uMatrix");
const uPointSize = gl.getUniformLocation(program, "uPointSize");
gl.enableVertexAttribArray(aPosition);
gl.enableVertexAttribArray(aColor);

let rotX = -0.15;
let rotY = 0.0;
let panX = 0.0;
let panY = 0.0;
let zoom = 2.25;
let dragging = false;
let dragButton = -1;
let moved = false;
let lastX = 0;
let lastY = 0;
let hoverIndex = -1;
let selectedIndex = -1;
let currentMatrix = new Float32Array(16);
let currentLabel = 0;
let mode = "assign";
let brushPx = 8;
let viewMode = "all";

function matMul(a, b) {{
  const o = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {{
    o[c * 4 + r] = a[0 * 4 + r] * b[c * 4 + 0] + a[1 * 4 + r] * b[c * 4 + 1] + a[2 * 4 + r] * b[c * 4 + 2] + a[3 * 4 + r] * b[c * 4 + 3];
  }}
  return o;
}}
function perspective(fovy, aspect, near, far) {{
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}}
function translate(x, y, z) {{ return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1]); }}
function rotateX(a) {{ const c=Math.cos(a), s=Math.sin(a); return new Float32Array([1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]); }}
function rotateY(a) {{ const c=Math.cos(a), s=Math.sin(a); return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]); }}

function transformPoint(i) {{
  const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
  const m = currentMatrix;
  const cx = m[0]*x + m[4]*y + m[8]*z + m[12];
  const cy = m[1]*x + m[5]*y + m[9]*z + m[13];
  const cz = m[2]*x + m[6]*y + m[10]*z + m[14];
  const cw = m[3]*x + m[7]*y + m[11]*z + m[15];
  if (cw <= 0) return null;
  return {{
    x: (cx / cw * 0.5 + 0.5) * canvas.clientWidth,
    y: (-cy / cw * 0.5 + 0.5) * canvas.clientHeight,
    z: cz / cw
  }};
}}
function nearestVertex(clientX, clientY) {{
  const rect = canvas.getBoundingClientRect();
  const mx = clientX - rect.left;
  const my = clientY - rect.top;
  let best = -1, bestD = Infinity;
  for (let i = 0; i < vertexCount; i++) {{
    const p = transformPoint(i);
    if (!p) continue;
    const dx = p.x - mx, dy = p.y - my;
    const d = dx * dx + dy * dy;
    if (d < bestD) {{ bestD = d; best = i; }}
  }}
  return {{ index: best, dist: Math.sqrt(bestD), mx, my }};
}}
function verticesInBrush(mx, my, centerIndex) {{
  if (brushPx <= 0) return [centerIndex];
  const picked = [];
  const r2 = brushPx * brushPx;
  for (let i = 0; i < vertexCount; i++) {{
    const p = transformPoint(i);
    if (!p) continue;
    const dx = p.x - mx, dy = p.y - my;
    if (dx * dx + dy * dy <= r2) picked.push(i);
  }}
  return picked.length ? picked : [centerIndex];
}}

function colorFor(i) {{
  const li = assigned[i];
  if (viewMode === "none") return li < 0 ? [210, 210, 210] : [55, 55, 55];
  if (viewMode === "current") {{
    if (li === currentLabel) return labelDefs[li].color;
    return li < 0 ? [92, 92, 92] : [55, 55, 55];
  }}
  if (li >= 0) return labelDefs[li].color;
  return [88, 88, 88];
}}
function updateColors() {{
  for (let i = 0; i < vertexCount; i++) {{
    let c = colorFor(i);
    if (i === hoverIndex) c = [255, 255, 255];
    if (i === selectedIndex) c = [255, 40, 40];
    colorData[i*3] = c[0] / 255;
    colorData[i*3+1] = c[1] / 255;
    colorData[i*3+2] = c[2] / 255;
  }}
  gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, colorData, gl.DYNAMIC_DRAW);
}}
function updateCounts() {{
  const counts = new Array(labelDefs.length).fill(0);
  let total = 0;
  for (let i = 0; i < vertexCount; i++) {{
    if (assigned[i] >= 0) {{ counts[assigned[i]]++; total++; }}
  }}
  document.getElementById("assignedText").textContent = `${{total}} / ${{vertexCount}}`;
  const root = document.getElementById("counts");
  root.innerHTML = "";
  labelDefs.forEach((d, i) => {{
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<span class="swatch" style="background: rgb(${{d.color[0]}},${{d.color[1]}},${{d.color[2]}})"></span><span>${{d.name}}: ${{counts[i]}}<br><span class="small">${{d.help}}</span></span>`;
    root.appendChild(row);
  }});
}}
function vertexText(i) {{
  if (i < 0) return "-";
  const p = rawPositions[i];
  const label = assigned[i] >= 0 ? labelDefs[assigned[i]].name : "unlabeled";
  return `${{i}} / ${{label}} / (${{p[0].toFixed(3)}}, ${{p[1].toFixed(3)}}, ${{p[2].toFixed(3)}})`;
}}
function applyAt(clientX, clientY) {{
  const n = nearestVertex(clientX, clientY);
  if (n.index < 0 || n.dist > 60) return;
  selectedIndex = n.index;
  document.getElementById("selectedText").textContent = vertexText(selectedIndex);
  if (mode === "inspect") return;
  const picked = verticesInBrush(n.mx, n.my, n.index);
  const prev = picked.map(i => [i, assigned[i]]);
  history.push(prev);
  for (const i of picked) assigned[i] = mode === "assign" ? currentLabel : -1;
  updateColors();
  updateCounts();
}}
function exportLabels() {{
  const out = {{
    format: "mhr_manual_vertex_labels_v2",
    label_definitions: labelDefs,
    labels: {{}},
  }};
  labelDefs.forEach((d, li) => {{
    const arr = [];
    for (let i = 0; i < vertexCount; i++) if (assigned[i] === li) arr.push(i);
    out.labels[d.name] = arr;
  }});
  document.getElementById("jsonText").value = JSON.stringify(out, null, 2);
  return out;
}}
function importLabels() {{
  const text = document.getElementById("jsonText").value.trim();
  if (!text) return;
  const data = JSON.parse(text);
  assigned.fill(-1);
  const labels = data.labels || data;
  labelDefs.forEach((d, li) => {{
    for (const idx of (labels[d.name] || [])) {{
      if (idx >= 0 && idx < vertexCount) assigned[idx] = li;
    }}
  }});
  history.length = 0;
  updateColors();
  updateCounts();
}}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.095, 0.095, 0.095, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  currentMatrix = matMul(perspective(Math.PI / 4, canvas.width / canvas.height, 0.01, 100), matMul(translate(panX, panY, -zoom), matMul(rotateY(rotY), rotateX(rotX))));
  gl.uniformMatrix4fv(uMatrix, false, currentMatrix);
  gl.uniform1f(uPointSize, Math.max(2.0, 3.4 * dpr));
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
  gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
  gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.POINTS, 0, vertexCount);
  requestAnimationFrame(draw);
}}

canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => {{
  dragging = true;
  dragButton = e.button;
  moved = false;
  lastX = e.clientX;
  lastY = e.clientY;
  if (e.button === 1) e.preventDefault();
}});
window.addEventListener("mouseup", e => {{
  if (dragging && dragButton === 0 && !moved && e.target === canvas) applyAt(e.clientX, e.clientY);
  dragging = false;
  dragButton = -1;
}});
window.addEventListener("mousemove", e => {{
  if (dragging) {{
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    if (dragButton === 1) {{
      panX += dx / Math.max(canvas.clientWidth, 1) * zoom * 1.5;
      panY -= dy / Math.max(canvas.clientHeight, 1) * zoom * 1.5;
    }} else {{
      rotY += dx * 0.01;
      rotX += dy * 0.01;
    }}
    lastX = e.clientX; lastY = e.clientY;
  }} else if (e.target === canvas) {{
    const n = nearestVertex(e.clientX, e.clientY);
    hoverIndex = n.dist <= 40 ? n.index : -1;
    document.getElementById("hoverText").textContent = vertexText(hoverIndex);
    updateColors();
  }}
}});
canvas.addEventListener("wheel", e => {{ e.preventDefault(); zoom = Math.min(8, Math.max(0.35, zoom * (1 + e.deltaY * 0.001))); }});

const labelSelect = document.getElementById("labelSelect");
labelDefs.forEach((d, i) => labelSelect.add(new Option(d.name, String(i))));
function updateLabelHelp() {{
  const d = labelDefs[currentLabel];
  document.getElementById("labelHelp").textContent = d ? d.help : "";
}}
labelSelect.addEventListener("change", () => {{ currentLabel = Number(labelSelect.value); updateLabelHelp(); updateColors(); }});
document.getElementById("modeSelect").addEventListener("change", e => mode = e.target.value);
document.getElementById("viewSelect").addEventListener("change", e => {{ viewMode = e.target.value; updateColors(); }});
document.getElementById("brushRange").addEventListener("input", e => {{ brushPx = Number(e.target.value); document.getElementById("brushText").textContent = `${{brushPx}}px`; }});
document.getElementById("brushText").textContent = `${{brushPx}}px`;
document.getElementById("resetViewBtn").addEventListener("click", () => {{ rotX = -0.15; rotY = 0; panX = 0; panY = 0; zoom = 2.25; }});
document.getElementById("undoBtn").addEventListener("click", () => {{
  const prev = history.pop();
  if (!prev) return;
  for (const [i, old] of prev) assigned[i] = old;
  updateColors(); updateCounts();
}});
document.getElementById("clearCurrentBtn").addEventListener("click", () => {{
  const prev = [];
  for (let i = 0; i < vertexCount; i++) if (assigned[i] === currentLabel) {{ prev.push([i, assigned[i]]); assigned[i] = -1; }}
  if (prev.length) history.push(prev);
  updateColors(); updateCounts();
}});
document.getElementById("exportBtn").addEventListener("click", exportLabels);
document.getElementById("importBtn").addEventListener("click", importLabels);
document.getElementById("downloadBtn").addEventListener("click", () => {{
  const data = exportLabels();
  const blob = new Blob([JSON.stringify(data, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "mhr_manual_vertex_labels.json";
  a.click();
  URL.revokeObjectURL(a.href);
}});

updateColors();
updateCounts();
updateLabelHelp();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""


def load_vertices(mhr_model_path: Path) -> tuple[np.ndarray, np.ndarray]:
    model = torch.jit.load(str(mhr_model_path), map_location="cpu")
    state_dict = model.state_dict()
    raw = state_dict["character_torch.mesh.rest_vertices"].cpu().numpy().astype(np.float32)
    normalized = raw.copy()
    normalized -= normalized.mean(axis=0, keepdims=True)
    scale = float(np.max(np.linalg.norm(normalized, axis=1)))
    if scale > 0:
        normalized /= scale
    return raw, normalized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhr-model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    raw, normalized = load_vertices(args.mhr_model)
    label_defs = [{"name": name, "color": color, "help": help_text} for name, color, help_text in LABELS]
    html = HTML.format(
        positions=json.dumps(normalized.reshape(-1).round(6).tolist(), separators=(",", ":")),
        raw_positions=json.dumps(raw.round(5).tolist(), separators=(",", ":")),
        label_defs=json.dumps(label_defs, ensure_ascii=False, separators=(",", ":")),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"vertices={len(raw)} labels={len(label_defs)}")


if __name__ == "__main__":
    main()
