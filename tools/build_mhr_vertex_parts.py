#!/usr/bin/env python3
"""Build fixed MHR vertex part indices from TorchScript LBS skin weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


PART_JOINT_GROUPS = {
    "left_upper_leg": list(range(2, 7)) + [14, 15],
    "left_lower_leg": [7, 8] + [16, 17],
    "right_upper_leg": list(range(18, 23)) + [30, 31],
    "right_lower_leg": [23, 24] + [32, 33],
    "torso": [1, 34, 35, 36, 37],
    "left_upper_arm": [38, 39, 40, 65, 66],
    "left_lower_arm": [41, 42, 67, 68],
    "left_hand": list(range(43, 65)) + [69, 71, 72, 73],
    "right_upper_arm": [74, 75, 76, 101, 102],
    "right_lower_arm": [77, 78, 103, 104],
    "right_hand": list(range(79, 101)) + [105, 107, 108, 109],
    "head": list(range(110, 127)),
}


def _best_joint_per_vertex(state_dict: dict[str, torch.Tensor]) -> np.ndarray:
    rest_vertices = state_dict["character_torch.mesh.rest_vertices"].cpu().numpy()
    vertex_count = int(rest_vertices.shape[0])
    vert_indices = state_dict[
        "character_torch.linear_blend_skinning.vert_indices_flattened"
    ].cpu().numpy().astype(np.int64)
    skin_indices = state_dict[
        "character_torch.linear_blend_skinning.skin_indices_flattened"
    ].cpu().numpy().astype(np.int64)
    skin_weights = state_dict[
        "character_torch.linear_blend_skinning.skin_weights_flattened"
    ].cpu().numpy().astype(np.float32)

    best_joint = np.full(vertex_count, -1, dtype=np.int64)
    best_weight = np.full(vertex_count, -1.0, dtype=np.float32)
    for vertex_index, joint_index, weight in zip(vert_indices, skin_indices, skin_weights):
        if weight > best_weight[vertex_index]:
            best_weight[vertex_index] = weight
            best_joint[vertex_index] = joint_index
    return best_joint


def build_vertex_parts(mhr_model_path: Path) -> dict[str, object]:
    model = torch.jit.load(str(mhr_model_path), map_location="cpu")
    state_dict = model.state_dict()
    best_joint = _best_joint_per_vertex(state_dict)

    parts: dict[str, list[int]] = {}
    assigned = np.zeros(best_joint.shape[0], dtype=bool)
    for part_name, joint_indices in PART_JOINT_GROUPS.items():
        mask = np.isin(best_joint, np.array(joint_indices, dtype=np.int64))
        indices = np.where(mask)[0].astype(int).tolist()
        parts[part_name] = indices
        assigned |= mask

    return {
        "source": str(mhr_model_path),
        "vertex_count": int(best_joint.shape[0]),
        "joint_groups": PART_JOINT_GROUPS,
        "part_counts": {name: len(indices) for name, indices in parts.items()},
        "unassigned_count": int((~assigned).sum()),
        "parts": parts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhr-model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    table = build_vertex_parts(args.mhr_model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, separators=(",", ":")), encoding="utf-8")

    print(f"wrote {args.out}")
    print("vertex_count", table["vertex_count"])
    print("unassigned_count", table["unassigned_count"])
    for name, count in table["part_counts"].items():
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
