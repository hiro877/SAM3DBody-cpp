#!/usr/bin/env python3
"""Create a contact sheet from the MHR mesh overlay panel of a frontend video."""

from __future__ import annotations

import argparse

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", default="0,10,20,30,40,50,60,74")
    parser.add_argument("--source-width", type=int, default=1280)
    args = parser.parse_args()

    frame_indices = [int(v) for v in args.frames.split(",") if v.strip()]
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")

    cell_w, cell_h = 320, 180
    label_h = 22
    tiles = []
    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise SystemExit(f"cannot read frame: {frame_index}")

        h, w = frame.shape[:2]
        # fast_sam_3dbody_frontend-3D.py outputs [original | skeleton | MHR overlay | side].
        if w >= args.source_width * 3:
            panel = frame[:, args.source_width * 2:args.source_width * 3]
        else:
            panel = frame
        panel = cv2.resize(panel, (cell_w, cell_h - label_h), interpolation=cv2.INTER_AREA)

        tile = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        tile[label_h:, :] = panel
        cv2.putText(
            tile, f"frame {frame_index} MHR mesh",
            (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
        tiles.append(tile)

    rows = [np.concatenate(tiles[i:i + 2], axis=1) for i in range(0, len(tiles), 2)]
    sheet = np.concatenate(rows, axis=0)
    cv2.imwrite(args.out, sheet)
    print(f"wrote {args.out} {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
