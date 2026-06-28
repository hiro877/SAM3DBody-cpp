#!/usr/bin/env python3
"""
fast_sam_3dbody_frontend-3D.py
Heavy frontend: C engine for detection + backbone + decoder + MHR FFN heads,
Python MHR body model for full 3D mesh, rendered like demo_webcam.py.

Usage:
  python fast_sam_3dbody_cpp/fast_sam_3dbody_frontend-3D.py --from assets/teaser.png
  python fast_sam_3dbody_cpp/fast_sam_3dbody_frontend-3D.py --from 0 --max-skeletons 3
  python fast_sam_3dbody_cpp/fast_sam_3dbody_frontend-3D.py --from video.mp4 --headless --out out.mp4
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pyrender
import torch
import trimesh
from PIL import Image

# Add repo root so sam_3d_body package is importable
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_sam3d_root = os.path.join(_repo_root, "Fast-SAM-3D-Body")
if os.path.isdir(os.path.join(_sam3d_root, "sam_3d_body")):
    sys.path.insert(0, _sam3d_root)
else:
    sys.path.insert(0, _repo_root)

from sam_3d_body.build_models import load_sam_3d_body
from sam_3d_body.visualization.renderer import create_raymond_lights
from tools.vis_utils import visualize_sample_together

# ──────────────────────────────────────────────────────────────────────────────
# ctypes structs  (must match fast_sam_3dbody_capi.h exactly)
# ──────────────────────────────────────────────────────────────────────────────

class FsbConfig(ctypes.Structure):
    _fields_ = [
        ("onnx_dir",        ctypes.c_char_p),
        ("gguf_path",       ctypes.c_char_p),
        ("yolo_path",       ctypes.c_char_p),
        ("cuda_device",     ctypes.c_int),
        ("skip_body_model", ctypes.c_int),
        ("person_thresh",   ctypes.c_float),
        ("person_nms_iou",  ctypes.c_float),
        ("max_persons",     ctypes.c_int),
        ("focal_x",         ctypes.c_float),
        ("focal_y",         ctypes.c_float),
        ("principal_x",     ctypes.c_float),
        ("principal_y",     ctypes.c_float),
    ]


class FsbResult(ctypes.Structure):
    _fields_ = [
        ("bbox",         ctypes.c_float * 4),
        ("focal_length", ctypes.c_float),
        ("pred_cam_t",   ctypes.c_float * 3),   # camera translation [tx, ty, tz] in camera space
        ("global_rot",   ctypes.c_float * 3),
        ("body_pose",    ctypes.c_float * 133),
        ("shape",        ctypes.c_float * 45),
        ("scale",        ctypes.c_float * 28),
        ("hand_pose",    ctypes.c_float * 108),
        ("face_params",  ctypes.c_float * 72),
        ("yolo_kps",     ctypes.c_float * 51),
        ("has_yolo_kps", ctypes.c_int),
        ("kps_3d",       ctypes.c_float * 210),
        ("kps_2d",       ctypes.c_float * 140),
        ("has_kps",      ctypes.c_int),
    ]


class FfmpegBgraVideoWriter:
    def __init__(self, path, fps, width, height):
        ext = os.path.splitext(path)[1].lower()
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgra",
            "-s", f"{int(width)}x{int(height)}",
            "-r", str(float(fps)),
            "-i", "-",
        ]
        if ext == ".mov":
            cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
        else:
            cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
                    "-b:v", "0", "-crf", "30"]
        cmd += [path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_bgra):
        if frame_bgra.ndim != 3 or frame_bgra.shape[2] != 4:
            raise ValueError("FfmpegBgraVideoWriter expects BGRA frames")
        self.proc.stdin.write(np.ascontiguousarray(frame_bgra).tobytes())

    def release(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg alpha video writer failed with exit code {ret}")


def load_library(lib_dir: str) -> ctypes.CDLL:
    lib_path = os.path.join(lib_dir, "libfast_sam_3dbody.so")
    if not os.path.exists(lib_path):
        sys.exit(f"Library not found: {lib_path}\nBuild the C++ project first.")

    prev = os.environ.get("LD_LIBRARY_PATH", "")
    ort_lib = os.path.join(lib_dir, "onnxruntime_dl", "lib")
    os.environ["LD_LIBRARY_PATH"] = ":".join(filter(None, [lib_dir, ort_lib, prev]))

    lib = ctypes.CDLL(lib_path)
    lib.fsb_create.restype  = ctypes.c_void_p
    lib.fsb_create.argtypes = []
    lib.fsb_destroy.restype  = None
    lib.fsb_destroy.argtypes = [ctypes.c_void_p]
    lib.fsb_load.restype  = ctypes.c_int
    lib.fsb_load.argtypes = [ctypes.c_void_p, ctypes.POINTER(FsbConfig)]
    lib.fsb_process_bgr.restype  = ctypes.c_int
    lib.fsb_process_bgr.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(FsbResult),
        ctypes.c_int,
    ]
    return lib


# ──────────────────────────────────────────────────────────────────────────────
# Per-person body model inference + packaging
# ──────────────────────────────────────────────────────────────────────────────

def _correct_pred_cam_t(pred_cam_t, j3d_np, result, fl, px, py,
                         conf_thresh=0.3):
    """
    Correct tx, ty in pred_cam_t using YOLO 2D keypoints and Python 3D joints.

    The C++ camera head single-pass output has unreliable tx, ty for
    non-frontal or unusual poses. YOLO gives accurate 2D positions for the
    17 COCO keypoints, and the first 17 MHR70 joints (j3d_np[:17]) are the
    same COCO keypoints in 3D body space. Together they linearly constrain:
        tx_k = (yolo_x[k] - px) * (j3d[k,2] + tz) / fl - j3d[k,0]
    Averaging over visible joints gives a robust corrected tx, ty.
    Falls back to a bbox-center estimate when no YOLO kps are available.
    """
    tz = float(pred_cam_t[2])

    # COCO index → MHR70 index. MHR70[9]=left_hip (not wrist!); wrists are at 62,41.
    _COCO_TO_MHR70 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]

    if result.has_yolo_kps:
        yolo = np.array(list(result.yolo_kps[:51])).reshape(17, 3)

        txs, tys = [], []
        for k in range(17):
            conf = float(yolo[k, 2])
            if conf < conf_thresh:
                continue
            j3d_k = j3d_np[_COCO_TO_MHR70[k]]
            d = float(j3d_k[2]) + tz
            if d < 1e-3:
                continue
            txs.append((float(yolo[k, 0]) - px) * d / fl - float(j3d_k[0]))
            tys.append((float(yolo[k, 1]) - py) * d / fl - float(j3d_k[1]))

        if txs:
            return np.array([np.mean(txs), np.mean(tys), tz], dtype=np.float32)

    # Fallback: project body root to bbox center
    bbox = np.array(list(result.bbox[:4]))
    bbox_cx = (bbox[0] + bbox[2]) * 0.5
    bbox_cy = (bbox[1] + bbox[3]) * 0.5
    root = j3d_np[0]  # pelvis ≈ [0,0,0] in body space
    d = float(root[2]) + tz
    tx = (bbox_cx - px) * d / fl - float(root[0])
    ty = (bbox_cy - py) * d / fl - float(root[1])
    return np.array([tx, ty, tz], dtype=np.float32)


def apply_person_bbox_white_mask(image, outputs, alpha=1.0, expand=0.0):
    if not outputs:
        return image
    out = image.copy()
    h, w = out.shape[:2]
    alpha = float(np.clip(alpha, 0.0, 1.0))
    expand = max(float(expand), 0.0)
    for person in outputs:
        bbox = person.get("bbox")
        if bbox is None:
            continue
        x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
        bw = x1 - x0
        bh = y1 - y0
        x0 -= bw * expand
        x1 += bw * expand
        y0 -= bh * expand
        y1 += bh * expand
        ix0 = int(np.clip(np.floor(x0), 0, w))
        iy0 = int(np.clip(np.floor(y0), 0, h))
        ix1 = int(np.clip(np.ceil(x1), 0, w))
        iy1 = int(np.clip(np.ceil(y1), 0, h))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        roi = out[iy0:iy1, ix0:ix1].astype(np.float32)
        white = np.full_like(roi, 255.0)
        out[iy0:iy1, ix0:ix1] = (roi * (1.0 - alpha) + white * alpha).astype(np.uint8)
    return out


def fsb_result_to_output(model, result: FsbResult, frame_h: int, frame_w: int,
                          device: str, principal_x: float, principal_y: float):
    """
    Run Python MHR body model on pose params from the C engine.
    Returns a dict compatible with visualize_sample_together.
    """
    def _t(arr, n):
        return torch.tensor(list(arr)[:n], dtype=torch.float32, device=device).unsqueeze(0)

    global_rot  = _t(result.global_rot,  3)
    body_pose   = _t(result.body_pose,  133)
    shape       = _t(result.shape,       45)
    scale       = _t(result.scale,       28)
    hand_pose   = _t(result.hand_pose,  108)
    face_params = _t(result.face_params, 72)

    # Python's training path always zeroes body_pose[62:116] (mhr_param_hand_idxs)
    # before replace_hands_in_pose fills the actual hand joints.  C++ compact_cont
    # fills those positions with values from the continuous representation that the
    # body model never sees during training — passing them through causes distorted
    # forearms and feet.  Mirror the Python convention by zeroing them here.
    body_pose[:, 62:116] = 0.0

    with torch.no_grad():
        out = model.head_pose.mhr_forward(
            global_trans=torch.zeros(1, 3, device=device),
            global_rot=global_rot,
            body_pose_params=body_pose,
            hand_pose_params=hand_pose,
            scale_params=scale,
            shape_params=shape,
            expr_params=face_params,
            return_keypoints=True,
        )

    if isinstance(out, tuple):
        verts, j3d = out[0], out[1]   # [1,18439,3], [1,308,3]
    else:
        verts, j3d = out, None

    # Match Python pipeline coordinate convention: [1,2] *= -1
    verts = verts.clone()
    verts[..., [1, 2]] *= -1

    if j3d is not None:
        j3d = j3d[:, :70].clone()   # [1, 70, 3]
        j3d[..., [1, 2]] *= -1

    verts_np = verts[0].cpu().float().numpy()   # [18439, 3]

    bbox = np.array(list(result.bbox[:4]))
    fl   = float(result.focal_length)
    px   = principal_x if principal_x > 0.0 else frame_w * 0.5
    py   = principal_y if principal_y > 0.0 else frame_h * 0.5

    # Correct tx,ty using YOLO 2D ↔ MHR70 3D COCO joint correspondences.
    # The C++ single-pass camera head gives unreliable tx,ty; YOLO 2D kps
    # (same 17 COCO joints as j3d_np[:17]) let us solve for them linearly.
    if j3d is not None:
        j3d_np = j3d[0].cpu().float().numpy()   # [70, 3]
        pred_cam_t = _correct_pred_cam_t(
            np.array(list(result.pred_cam_t[:3])), j3d_np, result, fl, px, py)
    else:
        pred_cam_t = np.array(list(result.pred_cam_t[:3]))
        j3d_np = None

    # Project 3-D keypoints to 2-D image space
    if j3d_np is not None:
        j3d_cam = j3d_np + pred_cam_t                    # [70, 3]
        dz = np.maximum(j3d_cam[:, 2:3], 1e-4)
        j2d = j3d_cam[:, :2] / dz * fl + np.array([px, py])  # [70, 2]
    else:
        j2d = np.zeros((70, 2), dtype=np.float32)

    return {
        "bbox":              bbox,
        "focal_length":      fl,
        "pred_cam_t":        pred_cam_t,
        "pred_vertices":     verts_np,
        "pred_keypoints_2d": j2d,
        "j3d":               j3d_np,
    }


# Minecraft/Alex voxel rendering

MHR70 = {
    "nose": 0,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_hip": 9,
    "right_hip": 10,
    "left_knee": 11,
    "right_knee": 12,
    "left_ankle": 13,
    "right_ankle": 14,
    "left_big_toe_tip": 15,
    "left_small_toe_tip": 16,
    "left_heel": 17,
    "right_big_toe_tip": 18,
    "right_small_toe_tip": 19,
    "right_heel": 20,
    "right_thumb_tip": 21,
    "right_index_tip": 25,
    "right_middle_tip": 29,
    "right_ring_tip": 33,
    "right_pinky_tip": 37,
    "right_wrist": 41,
    "left_thumb_tip": 42,
    "left_index_tip": 46,
    "left_middle_tip": 50,
    "left_ring_tip": 54,
    "left_pinky_tip": 58,
    "left_wrist": 62,
    "neck": 69,
}

MHR70_NAMES = [None] * 70
for _name, _idx in MHR70.items():
    MHR70_NAMES[_idx] = _name


def _json_vec3(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _angle_deg(a, b, c):
    va = np.array(a, dtype=np.float32) - np.array(b, dtype=np.float32)
    vc = np.array(c, dtype=np.float32) - np.array(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nc = float(np.linalg.norm(vc))
    if na < 1e-6 or nc < 1e-6:
        return 0.0
    cosv = float(np.clip(np.dot(va, vc) / (na * nc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosv)))


def _bend_normal(a, b, c):
    va = np.array(a, dtype=np.float32) - np.array(b, dtype=np.float32)
    vc = np.array(c, dtype=np.float32) - np.array(b, dtype=np.float32)
    n = np.cross(va, vc)
    return _safe_norm(n, [0.0, 0.0, 1.0])


def build_debug_pose_metrics(j):
    if j is None:
        return {}, {}
    angles = {
        "left_elbow_deg": _angle_deg(j[MHR70["left_shoulder"]], j[MHR70["left_elbow"]], j[MHR70["left_wrist"]]),
        "right_elbow_deg": _angle_deg(j[MHR70["right_shoulder"]], j[MHR70["right_elbow"]], j[MHR70["right_wrist"]]),
        "left_knee_deg": _angle_deg(j[MHR70["left_hip"]], j[MHR70["left_knee"]], j[MHR70["left_ankle"]]),
        "right_knee_deg": _angle_deg(j[MHR70["right_hip"]], j[MHR70["right_knee"]], j[MHR70["right_ankle"]]),
    }
    bend = {
        "left_elbow_normal": _json_vec3(_bend_normal(j[MHR70["left_shoulder"]], j[MHR70["left_elbow"]], j[MHR70["left_wrist"]])),
        "right_elbow_normal": _json_vec3(_bend_normal(j[MHR70["right_shoulder"]], j[MHR70["right_elbow"]], j[MHR70["right_wrist"]])),
        "left_knee_normal": _json_vec3(_bend_normal(j[MHR70["left_hip"]], j[MHR70["left_knee"]], j[MHR70["left_ankle"]])),
        "right_knee_normal": _json_vec3(_bend_normal(j[MHR70["right_hip"]], j[MHR70["right_knee"]], j[MHR70["right_ankle"]])),
    }
    return angles, bend


def _safe_norm(v, fallback):
    n = float(np.linalg.norm(v))
    if n > 1e-6:
        return (v / n).astype(np.float32)
    return np.array(fallback, dtype=np.float32)


def _closest_distance_to_segment(points, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        d = np.linalg.norm(points - a[None, :], axis=1)
        return d, np.zeros(points.shape[0], dtype=np.float32)
    t = np.clip(((points - a[None, :]) @ ab) / denom, 0.0, 1.0)
    closest = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(points - closest, axis=1), t.astype(np.float32)


def _part_frame_from_vertices(name, vertices, a, b, x_hint, radius, t_margin=0.10):
    if vertices is None or len(vertices) == 0:
        return None

    dist, t = _closest_distance_to_segment(vertices, a, b)
    mask = (dist <= radius) & (t >= -t_margin) & (t <= 1.0 + t_margin)
    pts = vertices[mask]
    if pts.shape[0] < 12:
        # Keep the frame available even when the approximate vertex selection is sparse.
        order = np.argsort(dist)
        pts = vertices[order[:min(128, len(order))]]

    center = pts.mean(axis=0).astype(np.float32)
    axis_y = _safe_norm(b - a, [0.0, 1.0, 0.0])

    rel_all = pts - center[None, :]
    rel_plane = rel_all - (rel_all @ axis_y)[:, None] * axis_y[None, :]
    if rel_plane.shape[0] >= 3 and float(np.linalg.norm(rel_plane)) > 1e-6:
        cov = rel_plane.T @ rel_plane / max(1, rel_plane.shape[0] - 1)
        vals, vecs = np.linalg.eigh(cov)
        axis_x = _safe_norm(vecs[:, int(np.argmax(vals))], x_hint)
    else:
        axis_x = _safe_norm(x_hint, [1.0, 0.0, 0.0])
    axis_x = axis_x - axis_y * float(np.dot(axis_x, axis_y))
    axis_x = _safe_norm(axis_x, x_hint)
    x_ref = np.array(x_hint, dtype=np.float32)
    x_ref = x_ref - axis_y * float(np.dot(x_ref, axis_y))
    if float(np.dot(axis_x, x_ref)) < 0.0:
        axis_x = -axis_x
    axis_z = _safe_norm(np.cross(axis_x, axis_y), [0.0, 0.0, 1.0])
    axis_x = _safe_norm(np.cross(axis_y, axis_z), [1.0, 0.0, 0.0])

    rel = pts - center[None, :]
    size = np.array([
        np.ptp(rel @ axis_x),
        np.ptp(rel @ axis_y),
        np.ptp(rel @ axis_z),
    ], dtype=np.float32)

    return {
        "name": name,
        "center": _json_vec3(center),
        "axis_x": _json_vec3(axis_x),
        "axis_y": _json_vec3(axis_y),
        "axis_z": _json_vec3(axis_z),
        "size": _json_vec3(size),
        "vertex_count": int(pts.shape[0]),
    }


def _part_frame_from_index_table(name, vertices, indices, y_hint, x_hint):
    if vertices is None or not indices:
        return None
    idx = np.array(indices, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
    if idx.size < 12:
        return None

    pts = vertices[idx]
    center = pts.mean(axis=0).astype(np.float32)
    axis_y = _safe_norm(y_hint, [0.0, 1.0, 0.0])
    rel_all = pts - center[None, :]
    rel_plane = rel_all - (rel_all @ axis_y)[:, None] * axis_y[None, :]
    if rel_plane.shape[0] >= 3 and float(np.linalg.norm(rel_plane)) > 1e-6:
        cov = rel_plane.T @ rel_plane / max(1, rel_plane.shape[0] - 1)
        vals, vecs = np.linalg.eigh(cov)
        axis_x = _safe_norm(vecs[:, int(np.argmax(vals))], x_hint)
    else:
        axis_x = _safe_norm(x_hint, [1.0, 0.0, 0.0])
    axis_x = axis_x - axis_y * float(np.dot(axis_x, axis_y))
    axis_x = _safe_norm(axis_x, x_hint)
    x_ref = np.array(x_hint, dtype=np.float32)
    x_ref = x_ref - axis_y * float(np.dot(x_ref, axis_y))
    if float(np.dot(axis_x, x_ref)) < 0.0:
        axis_x = -axis_x
    axis_z = _safe_norm(np.cross(axis_x, axis_y), [0.0, 0.0, 1.0])
    axis_x = _safe_norm(np.cross(axis_y, axis_z), [1.0, 0.0, 0.0])

    rel = pts - center[None, :]
    size = np.array([
        np.ptp(rel @ axis_x),
        np.ptp(rel @ axis_y),
        np.ptp(rel @ axis_z),
    ], dtype=np.float32)

    return {
        "name": name,
        "center": _json_vec3(center),
        "axis_x": _json_vec3(axis_x),
        "axis_y": _json_vec3(axis_y),
        "axis_z": _json_vec3(axis_z),
        "size": _json_vec3(size),
        "vertex_count": int(pts.shape[0]),
    }


def _mean_labeled_vertices(vertices, labels, name):
    indices = labels.get(name, [])
    if not indices:
        return None
    idx = np.array(indices, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
    if idx.size == 0:
        return None
    return vertices[idx].mean(axis=0).astype(np.float32)


def _manual_limb_part_frame(name, vertices, labels):
    root = _mean_labeled_vertices(vertices, labels, f"{name}_root_section")
    tip = _mean_labeled_vertices(vertices, labels, f"{name}_tip_section")
    if root is None or tip is None:
        return None

    center = ((root + tip) * 0.5).astype(np.float32)
    axis_y = _safe_norm(tip - root, [0.0, 1.0, 0.0])

    front = _mean_labeled_vertices(vertices, labels, f"{name}_front_surface")
    back = _mean_labeled_vertices(vertices, labels, f"{name}_back_surface")
    up = _mean_labeled_vertices(vertices, labels, f"{name}_up_surface")
    down = _mean_labeled_vertices(vertices, labels, f"{name}_down_surface")

    if front is not None and back is not None:
        axis_x = front - back
    elif up is not None and down is not None:
        axis_x = up - down
    else:
        axis_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    axis_x = axis_x - axis_y * float(np.dot(axis_x, axis_y))
    axis_x = _safe_norm(axis_x, [1.0, 0.0, 0.0])
    axis_z = _safe_norm(np.cross(axis_x, axis_y), [0.0, 0.0, 1.0])
    axis_x = _safe_norm(np.cross(axis_y, axis_z), [1.0, 0.0, 0.0])

    pts = []
    for suffix in ("root_section", "tip_section", "front_surface", "back_surface", "up_surface", "down_surface"):
        indices = labels.get(f"{name}_{suffix}", [])
        if indices:
            idx = np.array(indices, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
            if idx.size:
                pts.append(vertices[idx])
    if pts:
        all_pts = np.concatenate(pts, axis=0)
    else:
        all_pts = np.stack([root, tip], axis=0)
    rel = all_pts - center[None, :]
    size = np.array([
        np.ptp(rel @ axis_x),
        np.ptp(rel @ axis_y),
        np.ptp(rel @ axis_z),
    ], dtype=np.float32)

    return {
        "name": name,
        "center": _json_vec3(center),
        "axis_x": _json_vec3(axis_x),
        "axis_y": _json_vec3(axis_y),
        "axis_z": _json_vec3(axis_z),
        "size": _json_vec3(size),
        "vertex_count": int(all_pts.shape[0]),
        "source": "manual_vertex_labels",
    }


def _manual_leg_part_frame(name, vertices, labels):
    root = _mean_labeled_vertices(vertices, labels, f"{name}_root_section")
    tip = _mean_labeled_vertices(vertices, labels, f"{name}_tip_section")
    if root is None and name.endswith("_lower_leg"):
        upper_name = name.replace("_lower_leg", "_upper_leg")
        root = _mean_labeled_vertices(vertices, labels, f"{upper_name}_tip_section")
    if tip is None and name.endswith("_upper_leg"):
        lower_name = name.replace("_upper_leg", "_lower_leg")
        tip = _mean_labeled_vertices(vertices, labels, f"{lower_name}_root_section")
    if root is None or tip is None:
        return None

    center = ((root + tip) * 0.5).astype(np.float32)
    axis_y = _safe_norm(tip - root, [0.0, 1.0, 0.0])

    front = _mean_labeled_vertices(vertices, labels, f"{name}_front_surface")
    back = _mean_labeled_vertices(vertices, labels, f"{name}_back_surface")
    left = _mean_labeled_vertices(vertices, labels, f"{name}_left_surface")
    right = _mean_labeled_vertices(vertices, labels, f"{name}_right_surface")

    if left is not None and right is not None:
        axis_x = right - left
    elif front is not None and back is not None:
        axis_x = np.cross(axis_y, front - back)
    else:
        axis_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    axis_x = axis_x - axis_y * float(np.dot(axis_x, axis_y))
    axis_x = _safe_norm(axis_x, [1.0, 0.0, 0.0])

    if front is not None and back is not None:
        axis_z_ref = front - back
        if float(np.dot(np.cross(axis_x, axis_y), axis_z_ref)) < 0.0:
            axis_x = -axis_x

    axis_z = _safe_norm(np.cross(axis_x, axis_y), [0.0, 0.0, 1.0])
    axis_x = _safe_norm(np.cross(axis_y, axis_z), [1.0, 0.0, 0.0])

    pts = []
    for suffix in ("root_section", "tip_section", "front_surface", "back_surface", "left_surface", "right_surface"):
        indices = labels.get(f"{name}_{suffix}", [])
        if indices:
            idx = np.array(indices, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
            if idx.size:
                pts.append(vertices[idx])
    all_pts = np.concatenate(pts, axis=0) if pts else np.stack([root, tip], axis=0)
    rel = all_pts - center[None, :]
    size = np.array([
        np.ptp(rel @ axis_x),
        np.ptp(rel @ axis_y),
        np.ptp(rel @ axis_z),
    ], dtype=np.float32)

    return {
        "name": name,
        "center": _json_vec3(center),
        "axis_x": _json_vec3(axis_x),
        "axis_y": _json_vec3(axis_y),
        "axis_z": _json_vec3(axis_z),
        "size": _json_vec3(size),
        "vertex_count": int(all_pts.shape[0]),
        "source": "manual_vertex_labels",
    }


def _manual_torso_part_frame(vertices, labels):
    root = _mean_labeled_vertices(vertices, labels, "torso_root_section")
    tip = _mean_labeled_vertices(vertices, labels, "torso_tip_section")
    front = _mean_labeled_vertices(vertices, labels, "torso_front_surface")
    back = _mean_labeled_vertices(vertices, labels, "torso_back_surface")
    left = _mean_labeled_vertices(vertices, labels, "torso_left_surface")
    right = _mean_labeled_vertices(vertices, labels, "torso_right_surface")
    if root is None or tip is None:
        return None

    center_points = [p for p in (root, tip, front, back, left, right) if p is not None]
    center = np.mean(center_points, axis=0).astype(np.float32)
    axis_y = _safe_norm(tip - root, [0.0, 1.0, 0.0])

    if front is not None and back is not None:
        axis_z = front - back
    elif left is not None and right is not None:
        axis_z = np.cross(right - left, axis_y)
    else:
        axis_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    axis_z = axis_z - axis_y * float(np.dot(axis_z, axis_y))
    axis_z = _safe_norm(axis_z, [0.0, 0.0, 1.0])

    if left is not None and right is not None:
        axis_x = _safe_norm(right - left, [1.0, 0.0, 0.0])
        if float(np.dot(np.cross(axis_x, axis_y), axis_z)) < 0.0:
            axis_x = -axis_x
    axis_x = _safe_norm(np.cross(axis_y, axis_z), [1.0, 0.0, 0.0])
    axis_z = _safe_norm(np.cross(axis_x, axis_y), [0.0, 0.0, 1.0])

    pts = []
    for name in ("torso_root_section", "torso_tip_section", "torso_front_surface",
                 "torso_back_surface", "torso_left_surface", "torso_right_surface"):
        indices = labels.get(name, [])
        if indices:
            idx = np.array(indices, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
            if idx.size:
                pts.append(vertices[idx])
    all_pts = np.concatenate(pts, axis=0) if pts else np.stack([root, tip], axis=0)
    rel = all_pts - center[None, :]
    size = np.array([
        np.ptp(rel @ axis_x),
        np.ptp(rel @ axis_y),
        np.ptp(rel @ axis_z),
    ], dtype=np.float32)

    return {
        "name": "torso",
        "center": _json_vec3(center),
        "axis_x": _json_vec3(axis_x),
        "axis_y": _json_vec3(axis_y),
        "axis_z": _json_vec3(axis_z),
        "size": _json_vec3(size),
        "vertex_count": int(all_pts.shape[0]),
        "source": "manual_vertex_labels",
    }


def _manual_head_part_frame(vertices, labels):
    front = _mean_labeled_vertices(vertices, labels, "head_front_surface")
    back = _mean_labeled_vertices(vertices, labels, "head_back_surface")
    left = _mean_labeled_vertices(vertices, labels, "head_left_surface")
    right = _mean_labeled_vertices(vertices, labels, "head_right_surface")
    top = _mean_labeled_vertices(vertices, labels, "head_top_surface")
    if front is None or back is None:
        return None

    points = [p for p in (front, back, left, right, top) if p is not None]
    center = np.mean(points, axis=0).astype(np.float32)
    axis_z = _safe_norm(front - back, [0.0, 0.0, 1.0])
    if top is not None:
        axis_y = top - center
    else:
        axis_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    axis_y = axis_y - axis_z * float(np.dot(axis_y, axis_z))
    axis_y = _safe_norm(axis_y, [0.0, 1.0, 0.0])
    if left is not None and right is not None:
        axis_x = _safe_norm(right - left, [1.0, 0.0, 0.0])
        if float(np.dot(np.cross(axis_x, axis_y), axis_z)) < 0.0:
            axis_x = -axis_x
    axis_x = _safe_norm(np.cross(axis_y, axis_z), [1.0, 0.0, 0.0])
    axis_z = _safe_norm(np.cross(axis_x, axis_y), [0.0, 0.0, 1.0])

    pts = []
    for name in ("head_front_surface", "head_back_surface", "head_left_surface",
                 "head_right_surface", "head_top_surface", "head_center"):
        indices = labels.get(name, [])
        if indices:
            idx = np.array(indices, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
            if idx.size:
                pts.append(vertices[idx])
    all_pts = np.concatenate(pts, axis=0) if pts else np.stack(points, axis=0)
    rel = all_pts - center[None, :]
    size = np.array([
        np.ptp(rel @ axis_x),
        np.ptp(rel @ axis_y),
        np.ptp(rel @ axis_z),
    ], dtype=np.float32)

    return {
        "name": "head",
        "center": _json_vec3(center),
        "axis_x": _json_vec3(axis_x),
        "axis_y": _json_vec3(axis_y),
        "axis_z": _json_vec3(axis_z),
        "size": _json_vec3(size),
        "vertex_count": int(all_pts.shape[0]),
        "source": "manual_vertex_labels",
    }


def _manual_label_points(vertices, labels, label_name):
    indices = labels.get(label_name, [])
    if not indices:
        return None
    idx = np.array(indices, dtype=np.int64)
    idx = idx[(idx >= 0) & (idx < vertices.shape[0])]
    if idx.size == 0:
        return None
    return vertices[idx].astype(np.float32)


def _basis_from_semantic_axes(axis_x, axis_y, axis_z):
    y = _safe_norm(axis_y, [0.0, 1.0, 0.0])
    z = np.array(axis_z, dtype=np.float32)
    z = z - y * float(np.dot(z, y))
    z = _safe_norm(z, [0.0, 0.0, 1.0])
    x = np.array(axis_x, dtype=np.float32)
    x = x - y * float(np.dot(x, y)) - z * float(np.dot(x, z))
    if float(np.linalg.norm(x)) < 1e-6:
        x = np.cross(y, z)
    x = _safe_norm(x, [1.0, 0.0, 0.0])
    if float(np.dot(np.cross(x, y), z)) < 0.0:
        x = -x
    z = _safe_norm(np.cross(x, y), [0.0, 0.0, 1.0])
    x = _safe_norm(np.cross(y, z), [1.0, 0.0, 0.0])
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _manual_voxel_part_frame(name, vertices, labels, fallback_y, fallback_x,
                             head_scale=1.35, head_offset_y=0.0):
    root = _mean_labeled_vertices(vertices, labels, f"{name}_root_section")
    tip = _mean_labeled_vertices(vertices, labels, f"{name}_tip_section")
    if root is None and name.endswith("_lower_leg"):
        root = _mean_labeled_vertices(vertices, labels, f"{name.replace('_lower_leg', '_upper_leg')}_tip_section")
    if tip is None and name.endswith("_upper_leg"):
        tip = _mean_labeled_vertices(vertices, labels, f"{name.replace('_upper_leg', '_lower_leg')}_root_section")

    front = _mean_labeled_vertices(vertices, labels, f"{name}_front_surface")
    back = _mean_labeled_vertices(vertices, labels, f"{name}_back_surface")
    left = _mean_labeled_vertices(vertices, labels, f"{name}_left_surface")
    right = _mean_labeled_vertices(vertices, labels, f"{name}_right_surface")
    top = _mean_labeled_vertices(vertices, labels, f"{name}_top_surface")
    up = _mean_labeled_vertices(vertices, labels, f"{name}_up_surface")
    down = _mean_labeled_vertices(vertices, labels, f"{name}_down_surface")

    if name == "head":
        center_labels = ("head_front_surface", "head_back_surface", "head_left_surface",
                         "head_right_surface", "head_top_surface", "head_center")
    else:
        center_labels = (
            f"{name}_root_section", f"{name}_tip_section",
            f"{name}_front_surface", f"{name}_back_surface",
            f"{name}_left_surface", f"{name}_right_surface",
            f"{name}_top_surface", f"{name}_up_surface", f"{name}_down_surface",
        )
    pts = []
    for label_name in center_labels:
        p = _manual_label_points(vertices, labels, label_name)
        if p is not None:
            pts.append(p)
    if not pts:
        return None
    all_pts = np.concatenate(pts, axis=0)
    center = all_pts.mean(axis=0).astype(np.float32)

    if root is not None and tip is not None:
        if "_arm" in name or "_leg" in name:
            axis_y = root - tip
        else:
            axis_y = tip - root
    elif top is not None:
        axis_y = top - center
    elif up is not None and down is not None:
        axis_y = up - down
    else:
        axis_y = fallback_y

    if front is not None and back is not None:
        axis_z = front - back
    else:
        axis_z = np.cross(fallback_x, axis_y)

    if left is not None and right is not None:
        axis_x = right - left
    elif up is not None and down is not None and front is not None and back is not None:
        axis_x = np.cross(up - down, front - back)
    else:
        axis_x = np.cross(axis_y, axis_z)

    basis = _basis_from_semantic_axes(axis_x, axis_y, axis_z)
    rel = all_pts - center[None, :]
    size = np.array([
        max(float(np.ptp(rel @ basis[:, 0])), 1e-3),
        max(float(np.ptp(rel @ basis[:, 1])), 1e-3),
        max(float(np.ptp(rel @ basis[:, 2])), 1e-3),
    ], dtype=np.float32)
    if name == "head":
        # Keep the Minecraft head cubic, then lower the enlarged cube enough to
        # cover the visible neck gap.
        cube_size = max(float(np.max(size)) * head_scale, float(np.linalg.norm(fallback_y)) * head_scale)
        center = center - basis[:, 1] * (cube_size - float(size[1])) * 0.35
        center = center + basis[:, 1] * (cube_size * float(head_offset_y))
        size[:] = cube_size
    return center, size, basis


def _manual_voxel_part_key(name):
    if name == "head" or name == "torso":
        return name
    if name in (
        "left_upper_arm", "left_lower_arm", "left_hand",
        "right_upper_arm", "right_lower_arm", "right_hand",
        "left_upper_leg", "left_lower_leg", "left_foot",
        "right_upper_leg", "right_lower_leg", "right_foot",
    ):
        return name
    return None


def _skin_color_key(part_key):
    if part_key in ("head", "torso"):
        return part_key
    if part_key.startswith("left_") and ("arm" in part_key or part_key.endswith("_hand")):
        return "left_arm"
    if part_key.startswith("right_") and ("arm" in part_key or part_key.endswith("_hand")):
        return "right_arm"
    if part_key.startswith("left_") and ("leg" in part_key or part_key.endswith("_foot")):
        return "left_leg"
    if part_key.startswith("right_") and ("leg" in part_key or part_key.endswith("_foot")):
        return "right_leg"
    return part_key


def _manual_voxel_frames(person_output, manual_vertex_labels, head_scale=1.35,
                         head_offset_y=0.0, include_hands=False, include_feet=False):
    vertices = person_output.get("pred_vertices")
    j = person_output.get("j3d")
    if vertices is None or j is None or manual_vertex_labels is None:
        return None

    ls = j[MHR70["left_shoulder"]]
    rs = j[MHR70["right_shoulder"]]
    le = j[MHR70["left_elbow"]]
    re = j[MHR70["right_elbow"]]
    lw = j[MHR70["left_wrist"]]
    rw = j[MHR70["right_wrist"]]
    lh = j[MHR70["left_hip"]]
    rh = j[MHR70["right_hip"]]
    lk = j[MHR70["left_knee"]]
    rk = j[MHR70["right_knee"]]
    la = j[MHR70["left_ankle"]]
    ra = j[MHR70["right_ankle"]]
    neck = j[MHR70["neck"]]
    nose = j[MHR70["nose"]]
    body_right = _safe_norm(rs - ls, [1.0, 0.0, 0.0])
    hip_mid = (lh + rh) * 0.5

    specs = [
        ("torso", neck - hip_mid, body_right),
        ("head", nose - neck, body_right),
        ("left_upper_arm", le - ls, body_right),
        ("left_lower_arm", lw - le, body_right),
        ("right_upper_arm", re - rs, body_right),
        ("right_lower_arm", rw - re, body_right),
        ("left_upper_leg", lk - lh, body_right),
        ("left_lower_leg", la - lk, body_right),
        ("right_upper_leg", rk - rh, body_right),
        ("right_lower_leg", ra - rk, body_right),
    ]

    frames = []
    for name, fallback_y, fallback_x in specs:
        frame = _manual_voxel_part_frame(
            name, vertices, manual_vertex_labels, fallback_y, fallback_x,
            head_scale=head_scale, head_offset_y=head_offset_y)
        part_key = _manual_voxel_part_key(name)
        if frame is not None and part_key is not None:
            center, size, basis = frame
            frames.append((center, size, basis, part_key))
    frame_by_key = {part_key: (center, size, basis)
                    for center, size, basis, part_key in frames}

    if include_hands:
        hand_specs = [
            ("left_hand", "left_lower_arm", lw, np.mean([
                j[MHR70["left_thumb_tip"]],
                j[MHR70["left_index_tip"]],
                j[MHR70["left_middle_tip"]],
                j[MHR70["left_ring_tip"]],
                j[MHR70["left_pinky_tip"]],
            ], axis=0)),
            ("right_hand", "right_lower_arm", rw, np.mean([
                j[MHR70["right_thumb_tip"]],
                j[MHR70["right_index_tip"]],
                j[MHR70["right_middle_tip"]],
                j[MHR70["right_ring_tip"]],
                j[MHR70["right_pinky_tip"]],
            ], axis=0)),
        ]
        for part_key, lower_key, wrist, fingers in hand_specs:
            lower = frame_by_key.get(lower_key)
            if lower is None:
                continue
            _, lower_size, _ = lower
            hand_dir = fingers - wrist
            hand_len = max(float(np.linalg.norm(hand_dir)), float(lower_size[1]) * 0.28)
            hand_basis = _basis_from_y(-hand_dir, body_right)
            hand_center = wrist + _normalize(hand_dir, neck - hip_mid) * hand_len * 0.45
            hand_size = np.array([
                float(lower_size[0]) * 1.05,
                hand_len * 0.90,
                float(lower_size[2]) * 0.70,
            ], dtype=np.float32)
            frames.append((hand_center.astype(np.float32), hand_size, hand_basis, part_key))

    if include_feet:
        foot_specs = [
            ("left_foot", "left_lower_leg", la, np.mean([
                j[MHR70["left_big_toe_tip"]],
                j[MHR70["left_small_toe_tip"]],
                j[MHR70["left_heel"]],
            ], axis=0)),
            ("right_foot", "right_lower_leg", ra, np.mean([
                j[MHR70["right_big_toe_tip"]],
                j[MHR70["right_small_toe_tip"]],
                j[MHR70["right_heel"]],
            ], axis=0)),
        ]
        for part_key, lower_key, ankle, foot_center in foot_specs:
            lower = frame_by_key.get(lower_key)
            if lower is None:
                continue
            _, lower_size, _ = lower
            foot_dir = foot_center - ankle
            foot_len = max(float(np.linalg.norm(foot_dir)), float(lower_size[1]) * 0.28)
            foot_basis = _basis_from_y(-foot_dir, body_right)
            foot_size = np.array([
                float(lower_size[0]) * 0.95,
                foot_len * 1.10,
                float(lower_size[2]) * 0.65,
            ], dtype=np.float32)
            foot_pos = ankle + _normalize(foot_dir, hip_mid - neck) * foot_len * 0.45
            frames.append((foot_pos.astype(np.float32), foot_size, foot_basis, part_key))
    if len(frames) < 4:
        return None
    return frames


def load_mhr_vertex_parts(path):
    if not path:
        return None
    if not os.path.isfile(path):
        print(f"  [WARN] MHR vertex parts table not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    parts = data.get("parts")
    if not isinstance(parts, dict):
        print(f"  [WARN] Invalid MHR vertex parts table: {path}")
        return None
    print(f"[*] Loaded MHR vertex parts table: {path}")
    return parts


def load_mhr_manual_vertex_labels(path):
    if not path:
        return None
    if not os.path.isfile(path):
        print(f"  [WARN] MHR manual vertex labels not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    labels = data.get("labels", data)
    if not isinstance(labels, dict):
        print(f"  [WARN] Invalid MHR manual vertex labels: {path}")
        return None
    labels = {str(k): [int(i) for i in v] for k, v in labels.items() if isinstance(v, list)}
    print(f"[*] Loaded MHR manual vertex labels: {path}")
    return labels


def build_pred_vertex_parts(out, vertex_part_table=None, manual_vertex_labels=None):
    vertices = out.get("pred_vertices")
    j = out.get("j3d")
    if vertices is None or j is None:
        return []

    ls = j[MHR70["left_shoulder"]]
    rs = j[MHR70["right_shoulder"]]
    le = j[MHR70["left_elbow"]]
    re = j[MHR70["right_elbow"]]
    lw = j[MHR70["left_wrist"]]
    rw = j[MHR70["right_wrist"]]
    lh = j[MHR70["left_hip"]]
    rh = j[MHR70["right_hip"]]
    lk = j[MHR70["left_knee"]]
    rk = j[MHR70["right_knee"]]
    la = j[MHR70["left_ankle"]]
    ra = j[MHR70["right_ankle"]]
    neck = j[MHR70["neck"]]
    nose = j[MHR70["nose"]]

    shoulder_w = max(float(np.linalg.norm(rs - ls)), 1e-3)
    hip_mid = (lh + rh) * 0.5
    body_up = _safe_norm(neck - hip_mid, [0.0, 1.0, 0.0])
    body_right = _safe_norm(rs - ls, [1.0, 0.0, 0.0])

    if manual_vertex_labels is not None:
        parts = []
        torso = _manual_torso_part_frame(vertices, manual_vertex_labels)
        if torso is not None:
            parts.append(torso)
        head = _manual_head_part_frame(vertices, manual_vertex_labels)
        if head is not None:
            parts.append(head)
        for name in (
            "left_upper_arm", "left_lower_arm",
            "right_upper_arm", "right_lower_arm",
        ):
            part = _manual_limb_part_frame(name, vertices, manual_vertex_labels)
            if part is not None:
                parts.append(part)
        for name in (
            "left_upper_leg", "left_lower_leg",
            "right_upper_leg", "right_lower_leg",
        ):
            part = _manual_leg_part_frame(name, vertices, manual_vertex_labels)
            if part is not None:
                parts.append(part)
        return parts

    if vertex_part_table is not None:
        y_hints = {
            "torso": neck - hip_mid,
            "head": nose - neck,
            "left_upper_arm": le - ls,
            "left_lower_arm": lw - le,
            "right_upper_arm": re - rs,
            "right_lower_arm": rw - re,
            "left_upper_leg": lk - lh,
            "left_lower_leg": la - lk,
            "right_upper_leg": rk - rh,
            "right_lower_leg": ra - rk,
        }
        parts = []
        for name, y_hint in y_hints.items():
            part = _part_frame_from_index_table(
                name, vertices, vertex_part_table.get(name, []), y_hint, body_right)
            if part is not None:
                parts.append(part)
        return parts

    specs = [
        ("torso", hip_mid, neck, body_right, shoulder_w * 0.65, 0.25),
        ("head", neck, nose, body_right, shoulder_w * 0.45, 0.35),
        ("left_upper_arm", ls, le, body_right, shoulder_w * 0.28, 0.12),
        ("left_lower_arm", le, lw, body_right, shoulder_w * 0.25, 0.12),
        ("right_upper_arm", rs, re, body_right, shoulder_w * 0.28, 0.12),
        ("right_lower_arm", re, rw, body_right, shoulder_w * 0.25, 0.12),
        ("left_upper_leg", lh, lk, body_right, shoulder_w * 0.35, 0.12),
        ("left_lower_leg", lk, la, body_right, shoulder_w * 0.30, 0.12),
        ("right_upper_leg", rh, rk, body_right, shoulder_w * 0.35, 0.12),
        ("right_lower_leg", rk, ra, body_right, shoulder_w * 0.30, 0.12),
    ]

    parts = []
    for name, a, b, x_hint, radius, t_margin in specs:
        part = _part_frame_from_vertices(name, vertices, a, b, x_hint, radius, t_margin)
        if part is not None:
            parts.append(part)
    return parts


def _normalize(v, fallback=None, eps=1e-6):
    n = float(np.linalg.norm(v))
    if n > eps:
        return v / n
    if fallback is None:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return np.array(fallback, dtype=np.float32)


def _basis_from_y(y_axis, x_hint):
    y = _normalize(y_axis, [0.0, 1.0, 0.0])
    x = np.array(x_hint, dtype=np.float32)
    x = x - y * float(np.dot(x, y))
    x = _normalize(x, [1.0, 0.0, 0.0])
    z = _normalize(np.cross(x, y), [0.0, 0.0, 1.0])
    x = _normalize(np.cross(y, z), [1.0, 0.0, 0.0])
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _box_mesh(center, size, basis, color):
    sx, sy, sz = [float(v) for v in size]
    local = np.array([
        [-sx/2, -sy/2, -sz/2],
        [ sx/2, -sy/2, -sz/2],
        [ sx/2,  sy/2, -sz/2],
        [-sx/2,  sy/2, -sz/2],
        [-sx/2, -sy/2,  sz/2],
        [ sx/2, -sy/2,  sz/2],
        [ sx/2,  sy/2,  sz/2],
        [-sx/2,  sy/2,  sz/2],
    ], dtype=np.float32)
    vertices = center[None, :] + local @ basis.T
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [3, 2, 6], [3, 6, 7],
        [1, 5, 6], [1, 6, 2],
        [0, 3, 7], [0, 7, 4],
    ], dtype=np.int32)
    face_colors = np.tile(np.array(color, dtype=np.uint8), (faces.shape[0], 1))
    return vertices, faces, face_colors


def _skin_mean_rgba(skin, x, y, w, h, fallback):
    if skin is None:
        return fallback
    ih, iw = skin.shape[:2]
    x0 = max(0, min(iw, int(x)))
    y0 = max(0, min(ih, int(y)))
    x1 = max(x0 + 1, min(iw, int(x + w)))
    y1 = max(y0 + 1, min(ih, int(y + h)))
    patch = skin[y0:y1, x0:x1, :3]
    if patch.size == 0:
        return fallback
    bgr = patch.reshape(-1, 3).mean(axis=0)
    return [int(bgr[2]), int(bgr[1]), int(bgr[0]), 255]


def load_minecraft_skin(path):
    if not path:
        return None
    skin = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if skin is None:
        raise RuntimeError(f"Cannot read Minecraft skin: {path}")
    if skin.shape[1] != 64 or skin.shape[0] not in (32, 64):
        print(f"  [WARN] skin is {skin.shape[1]}x{skin.shape[0]}, expected 64x64 or 64x32")
    return skin


def minecraft_alex_colors(skin):
    return {
        "head": _skin_mean_rgba(skin, 8, 8, 8, 8, [230, 190, 160, 255]),
        "torso": _skin_mean_rgba(skin, 20, 20, 8, 12, [80, 140, 220, 255]),
        "right_arm": _skin_mean_rgba(skin, 44, 20, 3, 12, [230, 190, 160, 255]),
        "left_arm": _skin_mean_rgba(skin, 36, 52, 3, 12, [230, 190, 160, 255]),
        "right_leg": _skin_mean_rgba(skin, 4, 20, 4, 12, [70, 90, 170, 255]),
        "left_leg": _skin_mean_rgba(skin, 20, 52, 4, 12, [70, 90, 170, 255]),
    }


def find_minecraft_64x32_pair(skin_dir):
    if not skin_dir or not os.path.isdir(skin_dir):
        return None, None
    right_path, left_path = None, None
    for name in sorted(os.listdir(skin_dir)):
        lower = name.lower()
        if not lower.endswith(".png"):
            continue
        path = os.path.join(skin_dir, name)
        if "_right" in lower:
            right_path = path
        elif "_left" in lower:
            left_path = path
    return right_path, left_path


def load_minecraft_64x32_texture(skin_dir, arm_model="alex"):
    right_path, left_path = find_minecraft_64x32_pair(skin_dir)
    if right_path is None or left_path is None:
        return None

    right = cv2.imread(right_path, cv2.IMREAD_UNCHANGED)
    left = cv2.imread(left_path, cv2.IMREAD_UNCHANGED)
    if right is None or left is None:
        return None
    if right.shape[:2] != (32, 64) or left.shape[:2] != (32, 64):
        print(f"  [WARN] 64x32 texture skins must be 64x32: {right_path}, {left_path}")
        return None

    right_rgb = cv2.cvtColor(right[:, :, :3], cv2.COLOR_BGR2RGB)
    left_rgb = cv2.cvtColor(left[:, :, :3], cv2.COLOR_BGR2RGB)
    atlas = np.zeros((32, 132, 3), dtype=np.uint8)
    atlas[:, 0:64] = right_rgb
    atlas[:, 64:128] = left_rgb

    def mean_rgb(img_bgra, x, y, w, h, fallback):
        patch = img_bgra[y:y + h, x:x + w, :3]
        if patch.size == 0:
            return np.array(fallback, dtype=np.uint8)
        bgr = patch.reshape(-1, 3).mean(axis=0)
        return np.array([bgr[2], bgr[1], bgr[0]], dtype=np.uint8)

    cap_swatches = {
        "right_arm": (128, 0, 129, 1),
        "left_arm": (129, 0, 130, 1),
        "right_leg": (130, 0, 131, 1),
        "left_leg": (131, 0, 132, 1),
    }
    atlas[0, 128] = mean_rgb(right, 44, 20, 4, 12, [230, 190, 160])
    atlas[0, 129] = mean_rgb(left, 44, 20, 4, 12, [230, 190, 160])
    atlas[0, 130] = mean_rgb(right, 4, 20, 4, 12, [70, 90, 170])
    atlas[0, 131] = mean_rgb(left, 4, 20, 4, 12, [70, 90, 170])

    texture_scale = 8
    atlas = cv2.resize(
        atlas, (atlas.shape[1] * texture_scale, atlas.shape[0] * texture_scale),
        interpolation=cv2.INTER_NEAREST)
    print(f"[*] Minecraft texture skins: right={right_path}, left={left_path}, nearest_upscale={texture_scale}x")
    return {
        "image": Image.fromarray(atlas),
        "width": float(atlas.shape[1]),
        "height": float(atlas.shape[0]),
        "right_offset": 0.0,
        "left_offset": 64.0 * texture_scale,
        "scale": float(texture_scale),
        "cap_swatches": cap_swatches,
        "arm_model": str(arm_model).lower(),
        "right_path": right_path,
        "left_path": left_path,
    }


MINECRAFT_UV_64X32 = {
    "head": {
        "top": (8, 0, 16, 8),
        "bottom": (16, 0, 24, 8),
        "right": (0, 8, 8, 16),
        "front": (8, 8, 16, 16),
        "left": (16, 8, 24, 16),
        "back": (24, 8, 32, 16),
    },
    "torso": {
        "top": (20, 16, 28, 20),
        "bottom": (28, 16, 36, 20),
        "right": (16, 20, 20, 32),
        "front": (20, 20, 28, 32),
        "left": (28, 20, 32, 32),
        "back": (32, 20, 40, 32),
    },
    "leg": {
        "top": (4, 16, 8, 20),
        "bottom": (8, 16, 12, 20),
        "right": (0, 20, 4, 32),
        "front": (4, 20, 8, 32),
        "left": (8, 20, 12, 32),
        "back": (12, 20, 16, 32),
    },
}


MINECRAFT_ARM_UV_64X32_STEVE = {
    "top": (44, 16, 48, 20),
    "bottom": (48, 16, 52, 20),
    "right": (40, 20, 44, 32),
    "front": (44, 20, 48, 32),
    "left": (48, 20, 52, 32),
    "back": (52, 20, 56, 32),
}


MINECRAFT_ARM_UV_64X32_ALEX = {
    "top": (44, 16, 47, 20),
    "bottom": (47, 16, 50, 20),
    "right": (40, 20, 43, 32),
    "front": (43, 20, 47, 32),
    "left": (47, 20, 50, 32),
    "back": (50, 20, 54, 32),
}


MINECRAFT_LIMB_SEGMENT_Y = {
    "upper_arm": (20, 25),
    "lower_arm": (25, 29),
    "hand": (29, 32),
    "upper_leg": (20, 24),
    "lower_leg": (24, 29),
    "foot": (29, 32),
}


def _texture_base_part(part_key):
    if part_key in ("head", "torso"):
        return part_key
    if part_key.endswith("_hand") or "_arm" in part_key:
        return "arm"
    if part_key.endswith("_foot") or "_leg" in part_key:
        return "leg"
    return part_key


def _texture_segment_y(part_key):
    if part_key.endswith("_upper_arm"):
        return MINECRAFT_LIMB_SEGMENT_Y["upper_arm"]
    if part_key.endswith("_lower_arm"):
        return MINECRAFT_LIMB_SEGMENT_Y["lower_arm"]
    if part_key.endswith("_hand"):
        return MINECRAFT_LIMB_SEGMENT_Y["hand"]
    if part_key.endswith("_upper_leg"):
        return MINECRAFT_LIMB_SEGMENT_Y["upper_leg"]
    if part_key.endswith("_lower_leg"):
        return MINECRAFT_LIMB_SEGMENT_Y["lower_leg"]
    if part_key.endswith("_foot"):
        return MINECRAFT_LIMB_SEGMENT_Y["foot"]
    return None


def _uv_rect(texture, part_key, face_name, side_key):
    base_part = _texture_base_part(part_key)
    scale = float(texture.get("scale", 1.0))
    cap_swatches = texture.get("cap_swatches", {})
    cap_key = f"{side_key}_{base_part}" if base_part in ("arm", "leg") else part_key
    if face_name in ("top", "bottom") and base_part in ("arm", "leg") and cap_key in cap_swatches:
        x0, y0, x1, y1 = cap_swatches[cap_key]
        x0 *= scale
        y0 *= scale
        x1 *= scale
        y1 *= scale
    else:
        if base_part == "arm":
            arm_model = str(texture.get("arm_model", "alex")).lower()
            arm_uv = MINECRAFT_ARM_UV_64X32_STEVE if arm_model == "steve" else MINECRAFT_ARM_UV_64X32_ALEX
            x0, y0, x1, y1 = arm_uv[face_name]
        else:
            x0, y0, x1, y1 = MINECRAFT_UV_64X32[base_part][face_name]
        segment_y = _texture_segment_y(part_key)
        if segment_y is not None and face_name in ("front", "back", "left", "right"):
            y0, y1 = segment_y
        offset = texture["left_offset"] if side_key == "left" else texture["right_offset"]
        x0 = x0 * scale + offset
        x1 = x1 * scale + offset
        y0 *= scale
        y1 *= scale
    w = texture["width"]
    h = texture["height"]
    # UV origin is bottom-left, while skin coordinates are top-left.
    return np.array([
        [x0 / w, 1.0 - y1 / h],
        [x1 / w, 1.0 - y1 / h],
        [x1 / w, 1.0 - y0 / h],
        [x0 / w, 1.0 - y0 / h],
    ], dtype=np.float32)


def _texture_part_side(color_key):
    if color_key.startswith("left_"):
        return "left"
    return "right"


def _box_mesh_textured(center, size, basis, texture, part_key):
    sx, sy, sz = [float(v) for v in size]
    x0, x1 = -sx / 2, sx / 2
    y0, y1 = -sy / 2, sy / 2
    z0, z1 = -sz / 2, sz / 2
    quads = [
        ("front",  [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]),
        ("back",   [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]]),
        ("top",    [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]]),
        ("bottom", [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]),
        ("right",  [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]]),
        ("left",   [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]),
    ]
    vertices, faces, uvs = [], [], []
    side_key = _texture_part_side(part_key)
    for face_name, quad in quads:
        off = len(vertices)
        local = np.array(quad, dtype=np.float32)
        vertices.extend(center[None, :] + local @ basis.T)
        faces.extend([[off, off + 1, off + 2], [off, off + 2, off + 3]])
        uv = _uv_rect(texture, part_key, face_name, side_key)
        uvs.extend(uv)
    return (
        np.array(vertices, dtype=np.float32),
        np.array(faces, dtype=np.int32),
        np.array(uvs, dtype=np.float32),
    )


def build_minecraft_voxel_mesh(person_output, skin_colors, include_hands=False, include_feet=False,
                               manual_vertex_labels=None, head_scale=1.35, head_offset_y=0.0):
    j = person_output.get("j3d")
    if j is None:
        return None, None, None

    manual_frames = _manual_voxel_frames(
        person_output, manual_vertex_labels, head_scale=head_scale,
        head_offset_y=head_offset_y,
        include_hands=include_hands, include_feet=include_feet)
    if manual_frames is not None:
        verts_all, faces_all, colors_all = [], [], []
        for center, size, basis, color_key in manual_frames:
            v, f, c = _box_mesh(center, size, basis, skin_colors[_skin_color_key(color_key)])
            off = sum(len(vv) for vv in verts_all)
            verts_all.append(v)
            faces_all.append(f + off)
            colors_all.append(c)
        return (
            np.concatenate(verts_all, axis=0).astype(np.float32),
            np.concatenate(faces_all, axis=0).astype(np.int32),
            np.concatenate(colors_all, axis=0).astype(np.uint8),
        )

    ls = j[MHR70["left_shoulder"]]
    rs = j[MHR70["right_shoulder"]]
    le = j[MHR70["left_elbow"]]
    re = j[MHR70["right_elbow"]]
    lw = j[MHR70["left_wrist"]]
    rw = j[MHR70["right_wrist"]]
    lh = j[MHR70["left_hip"]]
    rh = j[MHR70["right_hip"]]
    lk = j[MHR70["left_knee"]]
    rk = j[MHR70["right_knee"]]
    la = j[MHR70["left_ankle"]]
    ra = j[MHR70["right_ankle"]]
    neck = j[MHR70["neck"]]
    nose = j[MHR70["nose"]]
    le_ear = j[MHR70["left_ear"]]
    re_ear = j[MHR70["right_ear"]]

    shoulder_w = max(float(np.linalg.norm(rs - ls)), 1e-3)
    hip_mid = (lh + rh) * 0.5
    body_up = _normalize(neck - hip_mid, [0.0, 1.0, 0.0])
    body_right = _normalize(rs - ls, [1.0, 0.0, 0.0])
    body_basis = _basis_from_y(body_up, body_right)

    verts_all, faces_all, colors_all = [], [], []

    def add_box(center, size, basis, color_key):
        v, f, c = _box_mesh(center, size, basis, skin_colors[_skin_color_key(color_key)])
        off = sum(len(vv) for vv in verts_all)
        verts_all.append(v)
        faces_all.append(f + off)
        colors_all.append(c)

    torso_h = max(float(np.linalg.norm(neck - hip_mid)), shoulder_w * 1.25)
    torso_w = shoulder_w * 0.95
    torso_d = shoulder_w * 0.42
    torso_center = (neck + hip_mid) * 0.5 - body_up * torso_h * 0.04
    add_box(torso_center, [torso_w, torso_h, torso_d], body_basis, "torso")

    head_center = np.mean([nose, le_ear, re_ear], axis=0)
    if np.linalg.norm(head_center - neck) < shoulder_w * 0.2:
        head_center = neck + body_up * shoulder_w * 0.55
    head_size = shoulder_w * 0.58
    head_basis = _basis_from_y(head_center - neck, body_right)
    add_box(head_center + body_up * head_size * 0.12,
            [head_size, head_size, head_size], head_basis, "head")

    arm_thick = shoulder_w * 0.23
    leg_thick = shoulder_w * 0.30
    limb_specs = [
        (ls, le, arm_thick, arm_thick, "left_upper_arm"),
        (le, lw, arm_thick * 0.96, arm_thick * 0.96, "left_lower_arm"),
        (rs, re, arm_thick, arm_thick, "right_upper_arm"),
        (re, rw, arm_thick * 0.96, arm_thick * 0.96, "right_lower_arm"),
        (lh, lk, leg_thick, leg_thick, "left_upper_leg"),
        (lk, la, leg_thick * 0.94, leg_thick * 0.94, "left_lower_leg"),
        (rh, rk, leg_thick, leg_thick, "right_upper_leg"),
        (rk, ra, leg_thick * 0.94, leg_thick * 0.94, "right_lower_leg"),
    ]
    for a, b, sx, sz, color_key in limb_specs:
        length = max(float(np.linalg.norm(b - a)), shoulder_w * 0.35)
        basis = _basis_from_y(a - b, body_right)
        add_box((a + b) * 0.5, [sx, length, sz], basis, color_key)

    if include_hands:
        hand_specs = [
            (
                lw,
                np.mean([
                    j[MHR70["left_thumb_tip"]],
                    j[MHR70["left_index_tip"]],
                    j[MHR70["left_middle_tip"]],
                    j[MHR70["left_ring_tip"]],
                    j[MHR70["left_pinky_tip"]],
                ], axis=0),
                "left_hand",
            ),
            (
                rw,
                np.mean([
                    j[MHR70["right_thumb_tip"]],
                    j[MHR70["right_index_tip"]],
                    j[MHR70["right_middle_tip"]],
                    j[MHR70["right_ring_tip"]],
                    j[MHR70["right_pinky_tip"]],
                ], axis=0),
                "right_hand",
            ),
        ]
        for wrist, fingers, color_key in hand_specs:
            hand_dir = fingers - wrist
            hand_len = max(float(np.linalg.norm(hand_dir)), shoulder_w * 0.18)
            hand_center = wrist + _normalize(hand_dir, body_up) * hand_len * 0.45
            hand_basis = _basis_from_y(-hand_dir, body_right)
            add_box(hand_center,
                    [arm_thick * 1.08, hand_len * 0.90, arm_thick * 0.62],
                    hand_basis, color_key)

    if include_feet:
        foot_specs = [
            (
                la,
                np.mean([
                    j[MHR70["left_big_toe_tip"]],
                    j[MHR70["left_small_toe_tip"]],
                    j[MHR70["left_heel"]],
                ], axis=0),
                "left_foot",
            ),
            (
                ra,
                np.mean([
                    j[MHR70["right_big_toe_tip"]],
                    j[MHR70["right_small_toe_tip"]],
                    j[MHR70["right_heel"]],
                ], axis=0),
                "right_foot",
            ),
        ]
        for ankle, foot_center, color_key in foot_specs:
            foot_dir = foot_center - ankle
            foot_len = max(float(np.linalg.norm(foot_dir)), shoulder_w * 0.28)
            foot_basis = _basis_from_y(-foot_dir, body_right)
            add_box(ankle + _normalize(foot_dir, -body_up) * foot_len * 0.45,
                    [leg_thick * 0.95, foot_len * 1.15, leg_thick * 0.55],
                    foot_basis, color_key)

    return (
        np.concatenate(verts_all, axis=0).astype(np.float32),
        np.concatenate(faces_all, axis=0).astype(np.int32),
        np.concatenate(colors_all, axis=0).astype(np.uint8),
    )


def build_minecraft_textured_voxel_mesh(person_output, texture, include_hands=False, include_feet=False,
                                        manual_vertex_labels=None, head_scale=1.35, head_offset_y=0.0):
    j = person_output.get("j3d")
    if j is None:
        return None, None, None

    manual_frames = _manual_voxel_frames(
        person_output, manual_vertex_labels, head_scale=head_scale,
        head_offset_y=head_offset_y,
        include_hands=include_hands, include_feet=include_feet)
    if manual_frames is not None:
        verts_all, faces_all, uvs_all = [], [], []
        for center, size, basis, part_key in manual_frames:
            v, f, uv = _box_mesh_textured(center, size, basis, texture, part_key)
            off = sum(len(vv) for vv in verts_all)
            verts_all.append(v)
            faces_all.append(f + off)
            uvs_all.append(uv)
        return (
            np.concatenate(verts_all, axis=0).astype(np.float32),
            np.concatenate(faces_all, axis=0).astype(np.int32),
            np.concatenate(uvs_all, axis=0).astype(np.float32),
        )

    ls = j[MHR70["left_shoulder"]]
    rs = j[MHR70["right_shoulder"]]
    le = j[MHR70["left_elbow"]]
    re = j[MHR70["right_elbow"]]
    lw = j[MHR70["left_wrist"]]
    rw = j[MHR70["right_wrist"]]
    lh = j[MHR70["left_hip"]]
    rh = j[MHR70["right_hip"]]
    lk = j[MHR70["left_knee"]]
    rk = j[MHR70["right_knee"]]
    la = j[MHR70["left_ankle"]]
    ra = j[MHR70["right_ankle"]]
    neck = j[MHR70["neck"]]
    nose = j[MHR70["nose"]]
    le_ear = j[MHR70["left_ear"]]
    re_ear = j[MHR70["right_ear"]]

    shoulder_w = max(float(np.linalg.norm(rs - ls)), 1e-3)
    hip_mid = (lh + rh) * 0.5
    body_up = _normalize(neck - hip_mid, [0.0, 1.0, 0.0])
    body_right = _normalize(rs - ls, [1.0, 0.0, 0.0])
    body_basis = _basis_from_y(body_up, body_right)

    verts_all, faces_all, uvs_all = [], [], []

    def add_box(center, size, basis, part_key):
        v, f, uv = _box_mesh_textured(center, size, basis, texture, part_key)
        off = sum(len(vv) for vv in verts_all)
        verts_all.append(v)
        faces_all.append(f + off)
        uvs_all.append(uv)

    torso_h = max(float(np.linalg.norm(neck - hip_mid)), shoulder_w * 1.25)
    torso_w = shoulder_w * 0.95
    torso_d = shoulder_w * 0.42
    torso_center = (neck + hip_mid) * 0.5 - body_up * torso_h * 0.04
    add_box(torso_center, [torso_w, torso_h, torso_d], body_basis, "torso")

    head_center = np.mean([nose, le_ear, re_ear], axis=0)
    if np.linalg.norm(head_center - neck) < shoulder_w * 0.2:
        head_center = neck + body_up * shoulder_w * 0.55
    head_size = shoulder_w * 0.58
    head_basis = _basis_from_y(head_center - neck, body_right)
    add_box(head_center + body_up * head_size * 0.12,
            [head_size, head_size, head_size], head_basis, "head")

    arm_thick = shoulder_w * 0.23
    leg_thick = shoulder_w * 0.30
    limb_specs = [
        (ls, le, arm_thick, arm_thick, "left_upper_arm"),
        (le, lw, arm_thick * 0.96, arm_thick * 0.96, "left_lower_arm"),
        (rs, re, arm_thick, arm_thick, "right_upper_arm"),
        (re, rw, arm_thick * 0.96, arm_thick * 0.96, "right_lower_arm"),
        (lh, lk, leg_thick, leg_thick, "left_upper_leg"),
        (lk, la, leg_thick * 0.94, leg_thick * 0.94, "left_lower_leg"),
        (rh, rk, leg_thick, leg_thick, "right_upper_leg"),
        (rk, ra, leg_thick * 0.94, leg_thick * 0.94, "right_lower_leg"),
    ]
    for a, b, sx, sz, part_key in limb_specs:
        length = max(float(np.linalg.norm(b - a)), shoulder_w * 0.35)
        basis = _basis_from_y(a - b, body_right)
        add_box((a + b) * 0.5, [sx, length, sz], basis, part_key)

    if include_hands:
        hand_specs = [
            (
                lw,
                np.mean([
                    j[MHR70["left_thumb_tip"]],
                    j[MHR70["left_index_tip"]],
                    j[MHR70["left_middle_tip"]],
                    j[MHR70["left_ring_tip"]],
                    j[MHR70["left_pinky_tip"]],
                ], axis=0),
                "left_hand",
            ),
            (
                rw,
                np.mean([
                    j[MHR70["right_thumb_tip"]],
                    j[MHR70["right_index_tip"]],
                    j[MHR70["right_middle_tip"]],
                    j[MHR70["right_ring_tip"]],
                    j[MHR70["right_pinky_tip"]],
                ], axis=0),
                "right_hand",
            ),
        ]
        for wrist, fingers, part_key in hand_specs:
            hand_dir = fingers - wrist
            hand_len = max(float(np.linalg.norm(hand_dir)), shoulder_w * 0.18)
            hand_center = wrist + _normalize(hand_dir, body_up) * hand_len * 0.45
            hand_basis = _basis_from_y(-hand_dir, body_right)
            add_box(hand_center,
                    [arm_thick * 1.08, hand_len * 0.90, arm_thick * 0.62],
                    hand_basis, part_key)

    if include_feet:
        foot_specs = [
            (
                la,
                np.mean([
                    j[MHR70["left_big_toe_tip"]],
                    j[MHR70["left_small_toe_tip"]],
                    j[MHR70["left_heel"]],
                ], axis=0),
                "left_foot",
            ),
            (
                ra,
                np.mean([
                    j[MHR70["right_big_toe_tip"]],
                    j[MHR70["right_small_toe_tip"]],
                    j[MHR70["right_heel"]],
                ], axis=0),
                "right_foot",
            ),
        ]
        for ankle, foot_center, part_key in foot_specs:
            foot_dir = foot_center - ankle
            foot_len = max(float(np.linalg.norm(foot_dir)), shoulder_w * 0.28)
            foot_basis = _basis_from_y(-foot_dir, body_right)
            add_box(ankle + _normalize(foot_dir, -body_up) * foot_len * 0.45,
                    [leg_thick * 0.95, foot_len * 1.15, leg_thick * 0.55],
                    foot_basis, part_key)

    return (
        np.concatenate(verts_all, axis=0).astype(np.float32),
        np.concatenate(faces_all, axis=0).astype(np.int32),
        np.concatenate(uvs_all, axis=0).astype(np.float32),
    )


def render_colored_mesh(vertices, faces, face_colors, cam_t, image, focal_length,
                        side_view=False, rot_angle=90, camera_center=None):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_f = image_rgb.astype(np.float32) / 255.0
    h, w = image.shape[:2]
    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    mesh = trimesh.Trimesh(vertices.copy(), faces.copy(), process=False)
    mesh.visual.face_colors = face_colors
    if side_view:
        rot = trimesh.transformations.rotation_matrix(np.radians(rot_angle), [0, 1, 0])
        mesh.apply_transform(rot)
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)

    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 0.0], ambient_light=(0.35, 0.35, 0.35))
    scene.add(mesh, "minecraft_voxels")
    camera_translation = cam_t.copy()
    camera_translation[0] *= -1.0
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = camera_translation
    if camera_center is None:
        camera_center = [w / 2.0, h / 2.0]
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length, cx=camera_center[0], cy=camera_center[1], zfar=1e12
    )
    scene.add(camera, pose=camera_pose)
    for node in create_raymond_lights():
        scene.add_node(node)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    color = color.astype(np.float32) / 255.0
    mask = color[:, :, 3:4]
    out = color[:, :, :3] * mask + image_f * (1.0 - mask)
    return cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def render_colored_mesh_bgra(vertices, faces, face_colors, cam_t, frame_shape, focal_length,
                             side_view=False, rot_angle=90, camera_center=None):
    h, w = frame_shape[:2]
    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    mesh = trimesh.Trimesh(vertices.copy(), faces.copy(), process=False)
    mesh.visual.face_colors = face_colors
    if side_view:
        rot = trimesh.transformations.rotation_matrix(np.radians(rot_angle), [0, 1, 0])
        mesh.apply_transform(rot)
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)

    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 0.0], ambient_light=(0.35, 0.35, 0.35))
    scene.add(mesh, "minecraft_voxels")
    camera_translation = cam_t.copy()
    camera_translation[0] *= -1.0
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = camera_translation
    if camera_center is None:
        camera_center = [w / 2.0, h / 2.0]
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length, cx=camera_center[0], cy=camera_center[1], zfar=1e12
    )
    scene.add(camera, pose=camera_pose)
    for node in create_raymond_lights():
        scene.add_node(node)
    color, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    color = color.copy()
    color[:, :, 3] = (depth > 0.0).astype(np.uint8) * 255
    return cv2.cvtColor(color.astype(np.uint8), cv2.COLOR_RGBA2BGRA)


def render_textured_mesh(vertices, faces, uvs, texture, cam_t, image, focal_length,
                         side_view=False, rot_angle=90, camera_center=None):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_f = image_rgb.astype(np.float32) / 255.0
    h, w = image.shape[:2]
    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    mesh = trimesh.Trimesh(vertices.copy(), faces.copy(), process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs.copy(), image=texture["image"])
    if side_view:
        rot = trimesh.transformations.rotation_matrix(np.radians(rot_angle), [0, 1, 0])
        mesh.apply_transform(rot)
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)

    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 0.0], ambient_light=(0.45, 0.45, 0.45))
    scene.add(mesh, "minecraft_textured_voxels")
    camera_translation = cam_t.copy()
    camera_translation[0] *= -1.0
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = camera_translation
    if camera_center is None:
        camera_center = [w / 2.0, h / 2.0]
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length, cx=camera_center[0], cy=camera_center[1], zfar=1e12
    )
    scene.add(camera, pose=camera_pose)
    for node in create_raymond_lights():
        scene.add_node(node)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    color = color.astype(np.float32) / 255.0
    mask = color[:, :, 3:4]
    out = color[:, :, :3] * mask + image_f * (1.0 - mask)
    return cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def render_textured_mesh_bgra(vertices, faces, uvs, texture, cam_t, frame_shape, focal_length,
                              side_view=False, rot_angle=90, camera_center=None):
    h, w = frame_shape[:2]
    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h)
    mesh = trimesh.Trimesh(vertices.copy(), faces.copy(), process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs.copy(), image=texture["image"])
    if side_view:
        rot = trimesh.transformations.rotation_matrix(np.radians(rot_angle), [0, 1, 0])
        mesh.apply_transform(rot)
    rot = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    mesh.apply_transform(rot)
    mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)

    scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 0.0], ambient_light=(0.45, 0.45, 0.45))
    scene.add(mesh, "minecraft_textured_voxels")
    camera_translation = cam_t.copy()
    camera_translation[0] *= -1.0
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = camera_translation
    if camera_center is None:
        camera_center = [w / 2.0, h / 2.0]
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length, cx=camera_center[0], cy=camera_center[1], zfar=1e12
    )
    scene.add(camera, pose=camera_pose)
    for node in create_raymond_lights():
        scene.add_node(node)
    color, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    color = color.copy()
    color[:, :, 3] = (depth > 0.0).astype(np.uint8) * 255
    return cv2.cvtColor(color.astype(np.uint8), cv2.COLOR_RGBA2BGRA)


def visualize_minecraft_together(img_cv2, outputs, skin_colors, camera_center=None,
                                 include_hands=False, include_feet=False,
                                 texture=None, manual_vertex_labels=None,
                                 head_scale=1.35, head_offset_y=0.0,
                                 output_mode="preview"):
    meshes = []
    for out in outputs:
        if texture is not None:
            v, f, c = build_minecraft_textured_voxel_mesh(
                out, texture, include_hands=include_hands, include_feet=include_feet,
                manual_vertex_labels=manual_vertex_labels, head_scale=head_scale,
                head_offset_y=head_offset_y)
        else:
            v, f, c = build_minecraft_voxel_mesh(
                out, skin_colors, include_hands=include_hands, include_feet=include_feet,
                manual_vertex_labels=manual_vertex_labels, head_scale=head_scale,
                head_offset_y=head_offset_y)
        if v is not None:
            meshes.append((v + out["pred_cam_t"], f, c, out))
    if not meshes:
        if output_mode == "model-front-alpha":
            return np.zeros((img_cv2.shape[0], img_cv2.shape[1], 4), dtype=np.uint8)
        blank = np.zeros_like(img_cv2)
        return np.concatenate([img_cv2, blank, blank, blank], axis=1)

    vertices_all, faces_all, attrs_all = [], [], []
    for v, f, c, _out in sorted(meshes, key=lambda m: -m[3]["pred_cam_t"][2]):
        off = sum(len(vv) for vv in vertices_all)
        vertices_all.append(v)
        faces_all.append(f + off)
        attrs_all.append(c)
    vertices = np.concatenate(vertices_all, axis=0)
    faces = np.concatenate(faces_all, axis=0)
    attrs = np.concatenate(attrs_all, axis=0)
    fake_cam_t = (np.max(vertices, axis=0) + np.min(vertices, axis=0)) * 0.5
    vertices = vertices - fake_cam_t
    focal = outputs[0]["focal_length"]

    if output_mode == "model-front-alpha":
        if texture is not None:
            return render_textured_mesh_bgra(vertices, faces, attrs, texture, fake_cam_t,
                                             img_cv2.shape, focal, camera_center=camera_center)
        return render_colored_mesh_bgra(vertices, faces, attrs, fake_cam_t,
                                        img_cv2.shape, focal, camera_center=camera_center)

    if texture is not None:
        front = render_textured_mesh(vertices, faces, attrs, texture, fake_cam_t, img_cv2, focal,
                                     camera_center=camera_center)
        side = render_textured_mesh(vertices, faces, attrs, texture, fake_cam_t,
                                    np.ones_like(img_cv2) * 255, focal,
                                    side_view=True, camera_center=camera_center)
    else:
        front = render_colored_mesh(vertices, faces, attrs, fake_cam_t, img_cv2, focal,
                                    camera_center=camera_center)
        side = render_colored_mesh(vertices, faces, attrs, fake_cam_t, np.ones_like(img_cv2) * 255,
                                   focal, side_view=True, camera_center=camera_center)
    return np.concatenate([img_cv2, front, side, front], axis=1)


def write_pose_jsonl_row(fp, frame_index, frame_h, frame_w, outputs, principal_x, principal_y,
                         vertex_part_table=None, manual_vertex_labels=None):
    people = []
    for out in outputs:
        j3d = out.get("j3d")
        if j3d is None:
            continue
        joints = {}
        for idx, name in enumerate(MHR70_NAMES):
            if name is None:
                name = f"mhr70_{idx}"
            joints[name] = [float(j3d[idx, 0]), float(j3d[idx, 1]), float(j3d[idx, 2])]
        debug_angles, debug_bend = build_debug_pose_metrics(j3d)
        people.append({
            "bbox": [float(v) for v in out["bbox"]],
            "focal_length": float(out["focal_length"]),
            "pred_cam_t": [float(v) for v in out["pred_cam_t"]],
            "pred_keypoints_2d": [{"x": float(out["pred_keypoints_2d"][idx, 0]),
                                   "y": float(out["pred_keypoints_2d"][idx, 1])}
                                  for idx in range(int(out["pred_keypoints_2d"].shape[0]))],
            "joint_names": [name if name is not None else f"mhr70_{idx}"
                            for idx, name in enumerate(MHR70_NAMES)],
            "joint_positions": [{"x": float(j3d[idx, 0]),
                                 "y": float(j3d[idx, 1]),
                                 "z": float(j3d[idx, 2])}
                                for idx in range(70)],
            "parts": build_pred_vertex_parts(out, vertex_part_table, manual_vertex_labels),
            "debug_angles": debug_angles,
            "debug_bend": debug_bend,
            "joints": joints,
        })
    row = {
        "frame": int(frame_index),
        "image_width": int(frame_w),
        "image_height": int(frame_h),
        "principal_x": float(principal_x if principal_x > 0.0 else frame_w * 0.5),
        "principal_y": float(principal_y if principal_y > 0.0 else frame_h * 0.5),
        "people": people,
    }
    fp.write(json.dumps(row, separators=(",", ":")) + "\n")
    fp.flush()


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SAM-3D-Body 3D frontend")
    cpp_dir = os.path.dirname(os.path.abspath(__file__))
    onnx    = os.path.join(cpp_dir, "onnx")
    build   = os.path.join(cpp_dir, "build")
    ckpt_root = _sam3d_root if os.path.isdir(os.path.join(_sam3d_root, "checkpoints")) else _repo_root
    ckpt_default = os.path.join(ckpt_root, "checkpoints", "sam-3d-body-dinov3")

    p.add_argument("--lib-dir",     default=build)
    p.add_argument("--onnx-dir",    default=onnx)
    p.add_argument("--gguf",        default=os.path.join(onnx, "pipeline.gguf"))
    p.add_argument("--yolo",        default=os.path.join(onnx, "yolo.onnx"))
    p.add_argument("--checkpoint",  default=os.path.join(ckpt_default, "model.ckpt"),
                   help="Path to SAM-3D-Body model.ckpt")
    p.add_argument("--mhr-model",   default=os.path.join(ckpt_default, "assets", "mhr_model.pt"),
                   help="Path to mhr_model.pt (TorchScript MHR body model)")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu",
                   help="PyTorch device for body model (default: auto)")
    p.add_argument("--from",        dest="src", default="0",
                   help="Webcam index, image path, or video path")
    p.add_argument("--cuda",        type=int,   default=0,
                   help="CUDA device index for C engine (-1 = CPU)")
    p.add_argument("--max-skeletons", type=int, default=0,
                   help="Max persons to process (0 = unlimited)")
    p.add_argument("--thresh",      type=float, default=0.5)
    p.add_argument("--nms",         type=float, default=0.45)
    p.add_argument("--fx",          type=float, default=0.0)
    p.add_argument("--fy",          type=float, default=0.0)
    p.add_argument("--cx",          type=float, default=0.0)
    p.add_argument("--cy",          type=float, default=0.0)
    p.add_argument("--render-mode", choices=("mesh", "minecraft"), default="mesh",
                   help="Render the MHR mesh or an Alex-style Minecraft voxel body")
    p.add_argument("--minecraft-output-mode", choices=("preview", "model-front-alpha"), default="preview",
                   help="Minecraft output layout. model-front-alpha writes front model only with transparent background")
    p.add_argument("--minecraft-skin-mode", choices=("texture", "solid"), default="texture",
                   help="Use full 64x32 Minecraft skin textures or solid representative colors")
    p.add_argument("--minecraft-arm-model", choices=("alex", "steve"), default="alex",
                   help="Minecraft arm skin layout for 64x32 textures; alex uses 3px-wide arm sides")
    p.add_argument("--skin-dir",    default=os.path.join(cpp_dir, "mincraft_skins", "64x32"),
                   help="Directory containing *_Right.png and *_Left.png 64x32 skins")
    p.add_argument("--skin",        default=os.path.join(cpp_dir, "mincraft_skins", "MomosuzuNene_01.png"),
                   help="Fallback skin PNG used by --minecraft-skin-mode solid or texture fallback")
    p.add_argument("--voxel-hands", dest="voxel_hands", action="store_true", default=False,
                   help="Add Minecraft voxel hands when --render-mode minecraft")
    p.add_argument("--no-voxel-hands", dest="voxel_hands", action="store_false",
                   help="Disable Minecraft voxel hands")
    p.add_argument("--voxel-feet",  dest="voxel_feet", action="store_true", default=False,
                   help="Add Minecraft voxel feet when --render-mode minecraft")
    p.add_argument("--no-voxel-feet", dest="voxel_feet", action="store_false",
                   help="Disable Minecraft voxel feet")
    p.add_argument("--voxel-head-scale", type=float, default=1.35,
                   help="Scale factor for the manual-label Minecraft head cube")
    p.add_argument("--voxel-head-offset-y", type=float, default=0.0,
                   help="Move the manual-label Minecraft head along its local up axis, in head-cube-size units")
    p.add_argument("--person-white-mask", action="store_true",
                   help="Fill detected person bbox area with white before overlay rendering")
    p.add_argument("--person-white-mask-alpha", type=float, default=1.0,
                   help="Opacity for --person-white-mask, from 0.0 to 1.0")
    p.add_argument("--person-white-mask-expand", type=float, default=0.0,
                   help="Fractional bbox expansion for --person-white-mask")
    p.add_argument("--headless",    action="store_true")
    p.add_argument("--out",         default="",
                   help="Write output to file (image or video)")
    p.add_argument("--pose-jsonl-out", default="",
                   help="Write per-frame MHR70 joints/camera data for Unity testing")
    p.add_argument("--mhr-vertex-parts", default=os.path.join(cpp_dir, "mhr_vertex_parts.json"),
                   help="Fixed MHR vertex part index table used for pose JSONL parts")
    p.add_argument("--mhr-manual-vertex-labels", default=os.path.join(cpp_dir, "mhr_manual_vertex_labels.json"),
                   help="Manual MHR vertex labels JSON. When set, pose JSONL parts use these labels before --mhr-vertex-parts")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load Python body model ────────────────────────────────────────────────
    print(f"[*] Loading SAM-3D-Body Python model from {args.checkpoint} …")
    t0 = time.perf_counter()
    model, _ = load_sam_3d_body(
        checkpoint_path=args.checkpoint,
        mhr_path=args.mhr_model,
        device=args.device,
    )
    model.eval()
    faces = model.head_pose.faces.cpu().numpy()
    print(f"    body model ready in {(time.perf_counter()-t0)*1000:.0f} ms")
    vertex_part_table = load_mhr_vertex_parts(args.mhr_vertex_parts)
    manual_vertex_labels = load_mhr_manual_vertex_labels(args.mhr_manual_vertex_labels)
    skin_colors = None
    minecraft_texture = None
    if args.render_mode == "minecraft":
        if args.minecraft_skin_mode == "texture":
            minecraft_texture = load_minecraft_64x32_texture(args.skin_dir, arm_model=args.minecraft_arm_model)
            if minecraft_texture is None:
                print(f"  [WARN] No usable *_Right.png/*_Left.png 64x32 pair in {args.skin_dir}; falling back to solid colors")
        skin = load_minecraft_skin(args.skin)
        skin_colors = minecraft_alex_colors(skin)
        if minecraft_texture is None:
            print(f"[*] Minecraft Alex voxel renderer using solid skin colors: {args.skin}")

    # ── Load C engine ─────────────────────────────────────────────────────────
    lib    = load_library(args.lib_dir)
    handle = lib.fsb_create()
    if not handle:
        sys.exit("fsb_create() returned NULL")

    cfg = FsbConfig(
        onnx_dir        = args.onnx_dir.encode(),
        gguf_path       = args.gguf.encode(),
        yolo_path       = args.yolo.encode(),
        cuda_device     = args.cuda,
        skip_body_model = 1,   # Python body model used instead
        person_thresh   = args.thresh,
        person_nms_iou  = args.nms,
        max_persons     = args.max_skeletons,
        focal_x         = args.fx,
        focal_y         = args.fy,
        principal_x     = args.cx,
        principal_y     = args.cy,
    )
    print("[*] Loading C engine …")
    t0 = time.perf_counter()
    if not lib.fsb_load(handle, ctypes.byref(cfg)):
        lib.fsb_destroy(handle)
        sys.exit("C engine load failed")
    print(f"    C engine ready in {(time.perf_counter()-t0)*1000:.0f} ms\n")

    MAX_RESULTS  = max(args.max_skeletons if args.max_skeletons > 0 else 32, 32)
    ResultArray  = FsbResult * MAX_RESULTS
    results_buf  = ResultArray()
    pose_fp = None
    if args.pose_jsonl_out:
        pose_fp = open(args.pose_jsonl_out, "w", encoding="utf-8")
        print(f"[*] Writing Unity pose JSONL: {args.pose_jsonl_out}")

    # ── Open input ────────────────────────────────────────────────────────────
    src      = args.src
    is_image = False
    cap      = None

    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
        if any(src.lower().endswith(e) for e in img_exts):
            is_image = True
        else:
            cap = cv2.VideoCapture(src)

    if not is_image and (cap is None or not cap.isOpened()):
        lib.fsb_destroy(handle)
        sys.exit(f"Cannot open input: {src}")

    # ── Output writer ─────────────────────────────────────────────────────────
    writer = None
    if args.out and not is_image:
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
        w_src   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_src   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if args.render_mode == "minecraft" and args.minecraft_output_mode == "model-front-alpha":
            writer = FfmpegBgraVideoWriter(args.out, fps_src, w_src, h_src)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(args.out, fourcc, fps_src, (w_src * 4, h_src))

    # ── Main loop ─────────────────────────────────────────────────────────────
    frame_count = 0
    fps_ema     = 0.0
    fps_alpha   = 0.1
    prev_t      = time.perf_counter()

    while True:
        if is_image:
            frame = cv2.imread(src)
            if frame is None:
                sys.exit(f"Cannot read image: {src}")
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

        H, W = frame.shape[:2]
        bgr_ptr = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        # ── C engine inference ────────────────────────────────────────────────
        t_inf = time.perf_counter()
        n = lib.fsb_process_bgr(handle, bgr_ptr, W, H, results_buf, MAX_RESULTS)
        inf_c_ms = (time.perf_counter() - t_inf) * 1000

        # ── Python body model ─────────────────────────────────────────────────
        t_py = time.perf_counter()
        outputs = []
        for i in range(n):
            try:
                out = fsb_result_to_output(
                    model, results_buf[i], H, W,
                    args.device, args.cx, args.cy,
                )
                outputs.append(out)
            except Exception as e:
                print(f"  [WARN] person {i} body model error: {e}")
        inf_py_ms = (time.perf_counter() - t_py) * 1000
        if pose_fp is not None:
            write_pose_jsonl_row(
                pose_fp, frame_count, H, W, outputs, args.cx, args.cy,
                vertex_part_table=vertex_part_table,
                manual_vertex_labels=manual_vertex_labels)

        # ── Visualise ─────────────────────────────────────────────────────────
        vis_frame = frame
        if args.person_white_mask and outputs:
            vis_frame = apply_person_bbox_white_mask(
                frame, outputs,
                alpha=args.person_white_mask_alpha,
                expand=args.person_white_mask_expand)
        if outputs:
            if args.render_mode == "minecraft":
                camera_center = [
                    args.cx if args.cx > 0.0 else W * 0.5,
                    args.cy if args.cy > 0.0 else H * 0.5,
                ]
                vis = visualize_minecraft_together(
                    vis_frame, outputs, skin_colors, camera_center=camera_center,
                    include_hands=args.voxel_hands,
                    include_feet=args.voxel_feet,
                    texture=minecraft_texture,
                    manual_vertex_labels=manual_vertex_labels,
                    head_scale=args.voxel_head_scale,
                    head_offset_y=args.voxel_head_offset_y,
                    output_mode=args.minecraft_output_mode).astype(np.uint8)
            else:
                vis = visualize_sample_together(vis_frame, outputs, faces).astype(np.uint8)
        else:
            # No detections: show original image 4× wide (match layout)
            if args.render_mode == "minecraft" and args.minecraft_output_mode == "model-front-alpha":
                vis = np.zeros((H, W, 4), dtype=np.uint8)
            else:
                blank = np.zeros_like(frame)
                vis   = np.concatenate([vis_frame, blank, blank, blank], axis=1)

        # ── HUD ───────────────────────────────────────────────────────────────
        now     = time.perf_counter()
        fps_ema = fps_alpha / (now - prev_t) + (1 - fps_alpha) * fps_ema
        prev_t  = now
        frame_count += 1

        hud = (f"FPS {fps_ema:.1f}  |  C:{inf_c_ms:.0f}ms  "
               f"Py:{inf_py_ms:.0f}ms  |  {n} person(s)")
        if args.max_skeletons:
            hud += f"  [max {args.max_skeletons}]"
        if not (args.render_mode == "minecraft" and args.minecraft_output_mode == "model-front-alpha"):
            h_vis = vis.shape[0]
            info_h = max(int(h_vis * 0.05), 20)
            vis[0:info_h, 0:600] = (vis[0:info_h, 0:600] * 0.3).astype(np.uint8)
            cv2.putText(vis, hud, (10, max(info_h - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        # ── Output ────────────────────────────────────────────────────────────
        if writer:
            writer.write(vis)
        if args.out and is_image:
            cv2.imwrite(args.out, vis)
            print(f"Saved {args.out}")

        if not args.headless:
            cv2.imshow("SAM-3D-Body  [orig | 2D skeleton | front mesh | side mesh]", vis)
            key = cv2.waitKey(1 if not is_image else 0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and args.out == "":
                save = f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(save, vis)
                print(f"  Saved {save}")

        if is_image:
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    if writer:
        writer.release()
    if pose_fp is not None:
        pose_fp.close()
    if cap:
        cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    lib.fsb_destroy(handle)

    if frame_count:
        print(f"Processed {frame_count} frame(s)  avg {fps_ema:.1f} fps")


if __name__ == "__main__":
    main()
