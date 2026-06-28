#!/usr/bin/env python3
"""Create a self-contained WebGL point viewer for MHR vertex parts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


PART_COLORS = {
    "head": [255, 216, 96],
    "torso": [80, 170, 255],
    "left_upper_arm": [255, 90, 90],
    "left_lower_arm": [255, 150, 150],
    "left_hand": [255, 210, 210],
    "right_upper_arm": [70, 230, 110],
    "right_lower_arm": [150, 245, 170],
    "right_hand": [210, 255, 220],
    "left_upper_leg": [175, 105, 255],
    "left_lower_leg": [215, 175, 255],
    "right_upper_leg": [255, 150, 55],
    "right_lower_leg": [255, 205, 130],
    "unassigned": [110, 110, 110],
}


HTML_TEMPLATE = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>MHR Vertex Parts Viewer</title>
<style>
html, body {{ margin: 0; height: 100%; background: #181818; color: #eeeeee; font-family: sans-serif; }}
#bar {{ position: fixed; left: 12px; top: 12px; z-index: 2; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
select, button {{ background: #2a2a2a; color: #eeeeee; border: 1px solid #555; padding: 6px 8px; }}
#legend {{ position: fixed; right: 12px; top: 12px; z-index: 2; background: rgba(20,20,20,.82); padding: 10px; max-height: calc(100vh - 48px); overflow: auto; }}
.row {{ display: flex; gap: 8px; align-items: center; margin: 4px 0; font-size: 13px; }}
.swatch {{ width: 14px; height: 14px; border: 1px solid #777; }}
canvas {{ display: block; width: 100vw; height: 100vh; }}
</style>
</head>
<body>
<div id="bar">
  <label>表示部位 <select id="partSelect"></select></label>
  <button id="resetBtn">Reset View</button>
  <span id="countText"></span>
</div>
<div id="legend"></div>
<canvas id="gl"></canvas>
<script>
const positions = new Float32Array({positions});
const partIds = new Uint16Array({part_ids});
const partNames = {part_names};
const partCounts = {part_counts};
const colorTable = {color_table};
const vertexCount = partIds.length;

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
if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
gl.useProgram(program);

const posBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, posBuffer);
gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
const aPosition = gl.getAttribLocation(program, "aPosition");
gl.enableVertexAttribArray(aPosition);
gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);

const colorData = new Float32Array(vertexCount * 3);
const colorBuffer = gl.createBuffer();
const aColor = gl.getAttribLocation(program, "aColor");
gl.enableVertexAttribArray(aColor);
const uMatrix = gl.getUniformLocation(program, "uMatrix");
const uPointSize = gl.getUniformLocation(program, "uPointSize");

let rotX = -0.15;
let rotY = 0.0;
let zoom = 2.25;
let selectedPart = -1;
let dragging = false;
let lastX = 0;
let lastY = 0;

function setColors() {{
  for (let i = 0; i < vertexCount; i++) {{
    const pid = partIds[i];
    let c = colorTable[pid];
    if (selectedPart >= 0) {{
      c = pid === selectedPart ? [255, 40, 40] : [70, 70, 70];
    }}
    colorData[i * 3 + 0] = c[0] / 255;
    colorData[i * 3 + 1] = c[1] / 255;
    colorData[i * 3 + 2] = c[2] / 255;
  }}
  gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, colorData, gl.DYNAMIC_DRAW);
  gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);
}}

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
function translate(z) {{ return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,z,1]); }}
function rotateX(a) {{
  const c = Math.cos(a), s = Math.sin(a);
  return new Float32Array([1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]);
}}
function rotateY(a) {{
  const c = Math.cos(a), s = Math.sin(a);
  return new Float32Array([c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]);
}}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth * dpr);
  const h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.095, 0.095, 0.095, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const p = perspective(Math.PI / 4, canvas.width / canvas.height, 0.01, 100);
  const m = matMul(translate(-zoom), matMul(rotateY(rotY), rotateX(rotX)));
  gl.uniformMatrix4fv(uMatrix, false, matMul(p, m));
  gl.uniform1f(uPointSize, Math.max(2.0, 3.5 * dpr));
  gl.drawArrays(gl.POINTS, 0, vertexCount);
  requestAnimationFrame(draw);
}}

canvas.addEventListener("mousedown", (e) => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", (e) => {{
  if (!dragging) return;
  rotY += (e.clientX - lastX) * 0.01;
  rotX += (e.clientY - lastY) * 0.01;
  lastX = e.clientX; lastY = e.clientY;
}});
canvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  zoom = Math.min(8, Math.max(0.4, zoom * (1 + e.deltaY * 0.001)));
}});

const select = document.getElementById("partSelect");
select.add(new Option("all parts", "-1"));
partNames.forEach((name, i) => select.add(new Option(`${{name}} (${{partCounts[i]}})`, String(i))));
select.addEventListener("change", () => {{
  selectedPart = Number(select.value);
  document.getElementById("countText").textContent = selectedPart < 0 ? `${{vertexCount}} vertices` : `${{partNames[selectedPart]}}: ${{partCounts[selectedPart]}} vertices`;
  setColors();
}});
document.getElementById("resetBtn").addEventListener("click", () => {{ rotX = -0.15; rotY = 0; zoom = 2.25; }});
document.getElementById("countText").textContent = `${{vertexCount}} vertices`;

const legend = document.getElementById("legend");
partNames.forEach((name, i) => {{
  const c = colorTable[i];
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `<span class="swatch" style="background: rgb(${{c[0]}},${{c[1]}},${{c[2]}})"></span><span>${{name}}: ${{partCounts[i]}}</span>`;
  legend.appendChild(row);
}});
setColors();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""


def load_rest_vertices(mhr_model_path: Path) -> np.ndarray:
    model = torch.jit.load(str(mhr_model_path), map_location="cpu")
    state_dict = model.state_dict()
    vertices = state_dict["character_torch.mesh.rest_vertices"].cpu().numpy().astype(np.float32)
    vertices -= vertices.mean(axis=0, keepdims=True)
    scale = float(np.max(np.linalg.norm(vertices, axis=1)))
    if scale > 0:
        vertices /= scale
    return vertices


def load_vertex_parts(path: Path) -> dict[str, list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: [int(i) for i in indices] for name, indices in data["parts"].items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhr-model", required=True, type=Path)
    parser.add_argument("--parts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    vertices = load_rest_vertices(args.mhr_model)
    parts = load_vertex_parts(args.parts)

    part_names = list(parts.keys()) + ["unassigned"]
    name_to_id = {name: i for i, name in enumerate(part_names)}
    part_ids = np.full(len(vertices), name_to_id["unassigned"], dtype=np.uint16)
    for name, indices in parts.items():
        part_ids[np.array(indices, dtype=np.int64)] = name_to_id[name]

    colors = [PART_COLORS.get(name, PART_COLORS["unassigned"]) for name in part_names]
    counts = [int(np.sum(part_ids == i)) for i in range(len(part_names))]

    html = HTML_TEMPLATE.format(
        positions=json.dumps(vertices.reshape(-1).round(6).tolist(), separators=(",", ":")),
        part_ids=json.dumps(part_ids.tolist(), separators=(",", ":")),
        part_names=json.dumps(part_names, ensure_ascii=False),
        part_counts=json.dumps(counts),
        color_table=json.dumps(colors),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out}")
    for name, count in zip(part_names, counts):
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
