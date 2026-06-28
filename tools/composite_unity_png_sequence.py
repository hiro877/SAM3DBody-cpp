import argparse
import glob
import json
import os

import cv2
import numpy as np


def alpha_composite_bgra(background_bgr, overlay_bgra):
    if overlay_bgra.shape[:2] != background_bgr.shape[:2]:
        overlay_bgra = cv2.resize(overlay_bgra, (background_bgr.shape[1], background_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    rgb = overlay_bgra[:, :, :3].astype(np.float32)
    alpha = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    bg = background_bgr.astype(np.float32)
    return np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)


def read_pose_bboxes(path, person_index=0):
    if not path:
        return None
    bboxes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            people = row.get("people") or []
            if len(people) <= person_index:
                bboxes.append(None)
                continue
            bbox = people[person_index].get("bbox")
            if not bbox or len(bbox) < 4:
                bboxes.append(None)
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            bboxes.append((x1, y1, x2, y2))
    return bboxes


def alpha_bbox(overlay_bgra, threshold=8):
    alpha = overlay_bgra[:, :, 3]
    mask = alpha > threshold
    h, w = alpha.shape[:2]
    coverage = float(np.count_nonzero(mask)) / float(max(1, h * w))
    if coverage > 0.80:
        # Some Unity render paths write an opaque canvas even when the camera
        # background is visually transparent/black. In that case, estimate the
        # background from the corners and find pixels that differ from it.
        rgb = overlay_bgra[:, :, :3].astype(np.int16)
        corner = np.concatenate([
            rgb[:8, :8].reshape(-1, 3),
            rgb[:8, -8:].reshape(-1, 3),
            rgb[-8:, :8].reshape(-1, 3),
            rgb[-8:, -8:].reshape(-1, 3),
        ], axis=0)
        bg = np.median(corner, axis=0)
        diff = np.linalg.norm(rgb - bg[None, None, :], axis=2)
        mask = diff > 10.0
        if float(np.count_nonzero(mask)) / float(max(1, h * w)) > 0.80:
            mask = alpha > threshold

    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def fit_overlay_to_bbox(overlay_bgra, target_bbox, frame_shape, scale=1.0, keep_aspect=True, anchor_bottom=False):
    src = alpha_bbox(overlay_bgra)
    if src is None or target_bbox is None:
        return overlay_bgra

    sx1, sy1, sx2, sy2 = src
    crop = overlay_bgra[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return overlay_bgra

    h, w = frame_shape[:2]
    x1, y1, x2, y2 = target_bbox
    tw = max(1.0, (x2 - x1) * scale)
    th = max(1.0, (y2 - y1) * scale)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    if keep_aspect:
        src_h, src_w = crop.shape[:2]
        if anchor_bottom:
            factor = th / max(src_h, 1)
        else:
            factor = min(tw / max(src_w, 1), th / max(src_h, 1))
        tw = max(1.0, src_w * factor)
        th = max(1.0, src_h * factor)

    rw = max(1, int(round(tw)))
    rh = max(1, int(round(th)))
    resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    dx1 = int(round(cx - rw * 0.5))
    if anchor_bottom:
        dy1 = int(round(y2 - rh))
    else:
        dy1 = int(round(cy - rh * 0.5))
    dx2 = dx1 + rw
    dy2 = dy1 + rh
    ox1 = max(0, dx1)
    oy1 = max(0, dy1)
    ox2 = min(w, dx2)
    oy2 = min(h, dy2)
    if ox1 >= ox2 or oy1 >= oy2:
        return out
    sx1 = ox1 - dx1
    sy1 = oy1 - dy1
    sx2 = sx1 + (ox2 - ox1)
    sy2 = sy1 + (oy2 - oy1)
    out[oy1:oy2, ox1:ox2] = resized[sy1:sy2, sx1:sx2]
    return out


def main():
    parser = argparse.ArgumentParser(description="Composite Unity transparent PNG sequence over the original video.")
    parser.add_argument("--video", required=True, help="Original input video path")
    parser.add_argument("--png-dir", required=True, help="Directory containing Unity transparent PNG sequence")
    parser.add_argument("--prefix", default="unity_pose_", help="PNG filename prefix")
    parser.add_argument("--out", required=True, help="Output video path")
    parser.add_argument("--fps", type=float, default=0.0, help="Override output FPS. Default: source FPS")
    parser.add_argument("--fourcc", default="mp4v", help="OpenCV fourcc, e.g. mp4v or avc1")
    parser.add_argument("--pose-jsonl", default="", help="Pose JSONL containing per-frame bbox")
    parser.add_argument("--fit-bbox", action="store_true", help="Fit Unity alpha region to the source person bbox before compositing")
    parser.add_argument("--bbox-scale", type=float, default=1.0, help="Scale target bbox when --fit-bbox is used")
    parser.add_argument("--stretch-bbox", action="store_true", help="Stretch overlay exactly to bbox instead of preserving aspect ratio")
    parser.add_argument("--anchor-bbox-bottom", action="store_true", help="Match pose_preview_composite_fit.png placement: scale by bbox height and align overlay bottom to bbox bottom")
    parser.add_argument("--person-index", type=int, default=0)
    args = parser.parse_args()

    png_paths = sorted(glob.glob(os.path.join(args.png_dir, f"{args.prefix}*.png")))
    if not png_paths:
        raise FileNotFoundError(f"No PNG files found: {os.path.join(args.png_dir, args.prefix + '*.png')}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = args.fps if args.fps > 0.0 else cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0.0:
        fps = 30.0
    bboxes = read_pose_bboxes(args.pose_jsonl, args.person_index) if args.pose_jsonl else None

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*args.fourcc), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {args.out}")

    frame_index = 0
    used = 0
    while frame_index < len(png_paths):
        ok, frame = cap.read()
        if not ok:
            break
        overlay = cv2.imread(png_paths[frame_index], cv2.IMREAD_UNCHANGED)
        if overlay is None:
            raise RuntimeError(f"Failed to read PNG: {png_paths[frame_index]}")
        if overlay.ndim != 3 or overlay.shape[2] != 4:
            raise RuntimeError(f"PNG must have alpha channel: {png_paths[frame_index]}")
        if args.fit_bbox:
            bbox = bboxes[frame_index] if bboxes is not None and frame_index < len(bboxes) else None
            overlay = fit_overlay_to_bbox(
                overlay,
                bbox,
                frame.shape,
                scale=args.bbox_scale,
                keep_aspect=not args.stretch_bbox,
                anchor_bottom=args.anchor_bbox_bottom,
            )
        writer.write(alpha_composite_bgra(frame, overlay))
        frame_index += 1
        used += 1

    cap.release()
    writer.release()
    print(f"Wrote {args.out} using {used} composited frame(s). Source PNGs={len(png_paths)} fps={fps:.3f}")


if __name__ == "__main__":
    main()
