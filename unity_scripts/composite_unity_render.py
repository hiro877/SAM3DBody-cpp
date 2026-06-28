#!/usr/bin/env python3
"""Composite a Unity transparent render over the source image.

This is a preview helper for the Unity renderer workflow:
1. Python/MHR writes pose.jsonl.
2. Unity applies the pose and renders a transparent PNG.
3. This script overlays that PNG on the original image.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def _load_first_person_bbox(pose_jsonl: Path) -> tuple[float, float, float, float]:
    with pose_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            people = row.get("people") or []
            if not people:
                raise ValueError(f"No people found in {pose_jsonl}")
            bbox = people[0].get("bbox")
            if not bbox or len(bbox) != 4:
                raise ValueError(f"No valid bbox found in first person of {pose_jsonl}")
            return tuple(float(v) for v in bbox)
    raise ValueError(f"No JSONL rows found in {pose_jsonl}")


def _fit_foreground_to_bbox(
    foreground: Image.Image,
    bbox: tuple[float, float, float, float],
    height_scale: float,
) -> tuple[Image.Image, tuple[int, int]]:
    alpha_bbox = foreground.getchannel("A").getbbox()
    if alpha_bbox is None:
        raise ValueError("Unity render has no visible alpha pixels")

    cropped = foreground.crop(alpha_bbox)
    x1, _y1, x2, y2 = bbox
    target_h = max(1.0, y2 - bbox[1])
    scale = (target_h * height_scale) / cropped.height
    new_size = (
        max(1, int(round(cropped.width * scale))),
        max(1, int(round(cropped.height * scale))),
    )
    resized = cropped.resize(new_size, Image.Resampling.LANCZOS)

    center_x = (x1 + x2) * 0.5
    paste_x = int(round(center_x - resized.width * 0.5))
    paste_y = int(round(y2 - resized.height))
    return resized, (paste_x, paste_y)


def composite_unity_render(
    source_image: Path,
    unity_png: Path,
    output_png: Path,
    pose_jsonl: Path | None,
    fit_to_bbox: bool,
    height_scale: float,
) -> None:
    background = Image.open(source_image).convert("RGBA")
    foreground = Image.open(unity_png).convert("RGBA")

    if foreground.size != background.size:
        foreground = foreground.resize(background.size, Image.Resampling.LANCZOS)

    output = background.copy()
    if fit_to_bbox:
        if pose_jsonl is None:
            raise ValueError("--pose-jsonl is required when --fit-to-bbox is used")
        bbox = _load_first_person_bbox(pose_jsonl)
        fitted, paste_xy = _fit_foreground_to_bbox(foreground, bbox, height_scale)
        output.alpha_composite(fitted, paste_xy)
    else:
        output.alpha_composite(foreground)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    output.save(output_png)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-image", required=True, type=Path)
    parser.add_argument("--unity-png", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pose-jsonl", type=Path)
    parser.add_argument("--fit-to-bbox", action="store_true")
    parser.add_argument("--height-scale", type=float, default=0.95)
    args = parser.parse_args()

    composite_unity_render(
        source_image=args.source_image,
        unity_png=args.unity_png,
        output_png=args.output,
        pose_jsonl=args.pose_jsonl,
        fit_to_bbox=args.fit_to_bbox,
        height_scale=args.height_scale,
    )


if __name__ == "__main__":
    main()
