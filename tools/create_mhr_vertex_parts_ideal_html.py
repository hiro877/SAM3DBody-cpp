#!/usr/bin/env python3
"""Create a simple idealized MHR vertex-part reference viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PARTS = [
    ("head", [255, 216, 96], [0.0, 1.72, 0.0], [0.46, 0.52, 0.38]),
    ("torso", [80, 170, 255], [0.0, 1.08, 0.0], [0.58, 0.78, 0.30]),
    ("left_upper_arm", [255, 90, 90], [-0.52, 1.25, 0.0], [0.24, 0.52, 0.24]),
    ("left_lower_arm", [255, 150, 150], [-0.52, 0.72, 0.0], [0.22, 0.52, 0.22]),
    ("left_hand", [255, 210, 210], [-0.52, 0.38, 0.0], [0.24, 0.18, 0.24]),
    ("right_upper_arm", [70, 230, 110], [0.52, 1.25, 0.0], [0.24, 0.52, 0.24]),
    ("right_lower_arm", [150, 245, 170], [0.52, 0.72, 0.0], [0.22, 0.52, 0.22]),
    ("right_hand", [210, 255, 220], [0.52, 0.38, 0.0], [0.24, 0.18, 0.24]),
    ("left_upper_leg", [175, 105, 255], [-0.18, 0.36, 0.0], [0.25, 0.62, 0.25]),
    ("left_lower_leg", [215, 175, 255], [-0.18, -0.28, 0.0], [0.23, 0.66, 0.23]),
    ("right_upper_leg", [255, 150, 55], [0.18, 0.36, 0.0], [0.25, 0.62, 0.25]),
    ("right_lower_leg", [255, 205, 130], [0.18, -0.28, 0.0], [0.23, 0.66, 0.23]),
]


HTML = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>MHR Vertex Parts Ideal</title>
<style>
html, body {{ margin: 0; height: 100%; background: #181818; color: #eee; font-family: sans-serif; overflow: hidden; }}
#bar {{ position: fixed; left: 12px; top: 12px; z-index: 2; display: flex; gap: 10px; align-items: center; }}
select, button {{ background: #2a2a2a; color: #eee; border: 1px solid #555; padding: 6px 8px; }}
#legend {{ position: fixed; right: 12px; top: 12px; z-index: 2; background: rgba(20,20,20,.84); padding: 10px; }}
.row {{ display: flex; gap: 8px; align-items: center; margin: 4px 0; font-size: 13px; }}
.swatch {{ width: 14px; height: 14px; border: 1px solid #777; }}
canvas {{ width: 100vw; height: 100vh; display: block; }}
</style>
</head>
<body>
<div id="bar">
  <label>表示部位 <select id="partSelect"></select></label>
  <button id="resetBtn">Reset View</button>
</div>
<div id="legend"></div>
<canvas id="gl"></canvas>
<script>
const parts = {parts_json};
const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl");

const vs = `
attribute vec3 aPosition;
attribute vec3 aColor;
uniform mat4 uMatrix;
varying vec3 vColor;
void main() {{
  gl_Position = uMatrix * vec4(aPosition, 1.0);
  vColor = aColor;
}}`;
const fs = `
precision mediump float;
varying vec3 vColor;
void main() {{ gl_FragColor = vec4(vColor, 1.0); }}`;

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

function addBox(outV, outC, center, size, color) {{
  const [cx, cy, cz] = center, [sx, sy, sz] = size.map(v => v / 2);
  const p = [
    [cx-sx,cy-sy,cz-sz], [cx+sx,cy-sy,cz-sz], [cx+sx,cy+sy,cz-sz], [cx-sx,cy+sy,cz-sz],
    [cx-sx,cy-sy,cz+sz], [cx+sx,cy-sy,cz+sz], [cx+sx,cy+sy,cz+sz], [cx-sx,cy+sy,cz+sz],
  ];
  const tri = [0,1,2,0,2,3, 4,6,5,4,7,6, 0,4,5,0,5,1, 3,2,6,3,6,7, 1,5,6,1,6,2, 0,3,7,0,7,4];
  for (const idx of tri) {{
    outV.push(...p[idx]);
    outC.push(color[0]/255, color[1]/255, color[2]/255);
  }}
}}

let selected = -1;
let rotX = -0.25, rotY = 0.0, zoom = 4.3;
let dragging = false, lastX = 0, lastY = 0;
const vbuf = gl.createBuffer(), cbuf = gl.createBuffer();
const aPosition = gl.getAttribLocation(program, "aPosition");
const aColor = gl.getAttribLocation(program, "aColor");
const uMatrix = gl.getUniformLocation(program, "uMatrix");
gl.enableVertexAttribArray(aPosition);
gl.enableVertexAttribArray(aColor);
let vertexCount = 0;

function rebuild() {{
  const verts = [], cols = [];
  parts.forEach((p, i) => {{
    const color = selected < 0 || selected === i ? p.color : [65, 65, 65];
    addBox(verts, cols, p.center, p.size, color);
  }});
  vertexCount = verts.length / 3;
  gl.bindBuffer(gl.ARRAY_BUFFER, vbuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, cbuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cols), gl.STATIC_DRAW);
}}

function matMul(a, b) {{
  const o = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {{
    o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
  }}
  return o;
}}
function perspective(fovy, aspect, near, far) {{
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}}
function translate(z) {{ return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,z,1]); }}
function rotateX(a) {{ const c=Math.cos(a),s=Math.sin(a); return new Float32Array([1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1]); }}
function rotateY(a) {{ const c=Math.cos(a),s=Math.sin(a); return new Float32Array([c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1]); }}

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.095,0.095,0.095,1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbuf);
  gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, cbuf);
  gl.vertexAttribPointer(aColor, 3, gl.FLOAT, false, 0, 0);
  const matrix = matMul(perspective(Math.PI/4, canvas.width/canvas.height, 0.01, 100), matMul(translate(-zoom), matMul(rotateY(rotY), rotateX(rotX))));
  gl.uniformMatrix4fv(uMatrix, false, matrix);
  gl.drawArrays(gl.TRIANGLES, 0, vertexCount);
  requestAnimationFrame(draw);
}}

canvas.addEventListener("mousedown", e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {{
  if (!dragging) return;
  rotY += (e.clientX - lastX) * 0.01;
  rotX += (e.clientY - lastY) * 0.01;
  lastX = e.clientX; lastY = e.clientY;
}});
canvas.addEventListener("wheel", e => {{ e.preventDefault(); zoom = Math.min(10, Math.max(1.0, zoom * (1 + e.deltaY * 0.001))); }});

const select = document.getElementById("partSelect");
select.add(new Option("all parts", "-1"));
parts.forEach((p, i) => select.add(new Option(p.name, String(i))));
select.addEventListener("change", () => {{ selected = Number(select.value); rebuild(); }});
document.getElementById("resetBtn").addEventListener("click", () => {{ rotX = -0.25; rotY = 0; zoom = 4.3; }});

const legend = document.getElementById("legend");
parts.forEach(p => {{
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `<span class="swatch" style="background: rgb(${{p.color[0]}},${{p.color[1]}},${{p.color[2]}})"></span><span>${{p.name}}</span>`;
  legend.appendChild(row);
}});

rebuild();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    parts = [
        {"name": name, "color": color, "center": center, "size": size}
        for name, color, center, size in PARTS
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(HTML.format(parts_json=json.dumps(parts)), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
