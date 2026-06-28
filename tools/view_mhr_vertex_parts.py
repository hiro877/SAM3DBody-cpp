#!/usr/bin/env python3
"""Export a colored 3D preview of MHR vertex parts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh


PART_COLORS = {
    "head": [255, 216, 96, 255],
    "torso": [80, 170, 255, 255],
    "left_upper_arm": [255, 120, 120, 255],
    "left_lower_arm": [255, 170, 170, 255],
    "left_hand": [255, 210, 210, 255],
    "right_upper_arm": [120, 255, 150, 255],
    "right_lower_arm": [170, 255, 190, 255],
    "right_hand": [210, 255, 220, 255],
    "left_upper_leg": [190, 130, 255, 255],
    "left_lower_leg": [215, 175, 255, 255],
    "right_upper_leg": [255, 165, 80, 255],
    "right_lower_leg": [255, 205, 130, 255],
}


def load_rest_mesh(mhr_model_path: Path) -> tuple[np.ndarray, np.ndarray]:
    model = torch.jit.load(str(mhr_model_path), map_location="cpu")
    state_dict = model.state_dict()
    vertices = state_dict["character_torch.mesh.rest_vertices"].cpu().numpy().astype(np.float32)
    faces = state_dict["character_torch.mesh.faces"].cpu().numpy().astype(np.int64)
    return vertices, faces


def load_vertex_parts(path: Path) -> dict[str, list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: [int(i) for i in indices] for name, indices in data["parts"].items()}


def assign_face_parts(faces: np.ndarray, parts: dict[str, list[int]]) -> np.ndarray:
    vertex_to_part = np.full(int(faces.max()) + 1, "unassigned", dtype=object)
    for part_name, indices in parts.items():
        vertex_to_part[np.array(indices, dtype=np.int64)] = part_name

    face_parts = []
    for face in faces:
        names, counts = np.unique(vertex_to_part[face], return_counts=True)
        face_parts.append(str(names[int(np.argmax(counts))]))
    return np.array(face_parts, dtype=object)


def material_for(name: str, color: list[int]) -> trimesh.visual.material.SimpleMaterial:
    return trimesh.visual.material.SimpleMaterial(
        diffuse=np.array(color, dtype=np.uint8),
        ambient=np.array(color, dtype=np.uint8),
        specular=np.array([10, 10, 10, 255], dtype=np.uint8),
        glossiness=1.0,
        name=name,
    )


def build_colored_scene(
    vertices: np.ndarray,
    faces: np.ndarray,
    parts: dict[str, list[int]],
    selected_part: str | None,
) -> trimesh.Scene:
    if selected_part and selected_part not in parts:
            raise ValueError(f"Part not found or empty: {selected_part}")

    face_parts = assign_face_parts(faces, parts)
    scene = trimesh.Scene()
    ordered_names = list(parts.keys()) + ["unassigned"]

    for part_name in ordered_names:
        mask = face_parts == part_name
        if not np.any(mask):
            continue

        if selected_part:
            color = [255, 40, 40, 255] if part_name == selected_part else [80, 80, 80, 255]
        else:
            color = PART_COLORS.get(part_name, [120, 120, 120, 255])

        submesh = trimesh.Trimesh(vertices=vertices, faces=faces[mask], process=False)
        submesh.visual = trimesh.visual.TextureVisuals(material=material_for(part_name, color))
        scene.add_geometry(submesh, node_name=part_name, geom_name=part_name)

    return scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhr-model", required=True, type=Path)
    parser.add_argument("--parts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--part", default="", help="Highlight one part only")
    args = parser.parse_args()

    vertices, faces = load_rest_mesh(args.mhr_model)
    parts = load_vertex_parts(args.parts)
    scene = build_colored_scene(vertices, faces, parts, args.part or None)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(str(args.out))
    print(f"wrote {args.out}")
    print(f"vertices={len(vertices)} faces={len(faces)}")
    for name, indices in parts.items():
        print(f"{name}: {len(indices)}")


if __name__ == "__main__":
    main()
