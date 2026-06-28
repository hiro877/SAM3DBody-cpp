#!/usr/bin/env python3
"""Build a geometric ideal vertex-part table on the MHR rest mesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_rest_vertices(mhr_model_path: Path) -> np.ndarray:
    model = torch.jit.load(str(mhr_model_path), map_location="cpu")
    state_dict = model.state_dict()
    return state_dict["character_torch.mesh.rest_vertices"].cpu().numpy().astype(np.float32)


def assign_parts(vertices: np.ndarray) -> dict[str, list[int]]:
    x = vertices[:, 0]
    y = vertices[:, 1]
    z = vertices[:, 2]

    abs_x = np.abs(x)

    parts: dict[str, list[int]] = {
        "head": [],
        "torso": [],
        "left_upper_arm": [],
        "left_lower_arm": [],
        "left_hand": [],
        "right_upper_arm": [],
        "right_lower_arm": [],
        "right_hand": [],
        "left_upper_leg": [],
        "left_lower_leg": [],
        "right_upper_leg": [],
        "right_lower_leg": [],
    }

    # These thresholds intentionally describe a human-readable ideal partition,
    # not the learned MHR skeleton. They are meant for visual comparison.
    head = y >= 148.0
    torso = (y >= 63.0) & (y < 148.0) & (abs_x < 28.0)
    arms = (y >= 45.0) & (y < 148.0) & (abs_x >= 28.0)
    legs = y < 63.0

    left = x < 0
    right = ~left

    upper_arm = arms & (abs_x < 43.0)
    lower_arm = arms & (abs_x >= 43.0) & (abs_x < 57.0)
    hand = arms & (abs_x >= 57.0)

    upper_leg = legs & (y >= 28.0)
    lower_leg = legs & (y < 28.0)

    masks = {
        "head": head,
        "torso": torso,
        "left_upper_arm": upper_arm & left,
        "left_lower_arm": lower_arm & left,
        "left_hand": hand & left,
        "right_upper_arm": upper_arm & right,
        "right_lower_arm": lower_arm & right,
        "right_hand": hand & right,
        "left_upper_leg": upper_leg & left,
        "left_lower_leg": lower_leg & left,
        "right_upper_leg": upper_leg & right,
        "right_lower_leg": lower_leg & right,
    }

    assigned = np.zeros(len(vertices), dtype=bool)
    for name, mask in masks.items():
        indices = np.flatnonzero(mask).astype(int).tolist()
        parts[name] = indices
        assigned |= mask

    # Keep the table explicit but do not force ambiguous vertices into a part.
    # The HTML viewer will show these as unassigned.
    return parts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhr-model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    vertices = load_rest_vertices(args.mhr_model)
    parts = assign_parts(vertices)
    assigned = len(set(i for indices in parts.values() for i in indices))

    data = {
        "source": str(args.mhr_model),
        "method": "geometric_ideal_rest_mesh",
        "vertex_count": int(len(vertices)),
        "part_counts": {name: len(indices) for name, indices in parts.items()},
        "unassigned_count": int(len(vertices) - assigned),
        "parts": parts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")
    for name, indices in parts.items():
        print(f"{name}: {len(indices)}")
    print(f"unassigned: {len(vertices) - assigned}")


if __name__ == "__main__":
    main()
