#!/usr/bin/env python3
"""Print counts from an exported MHR manual vertex label JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()

    data = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = data.get("labels", data)
    print(f"format: {data.get('format', 'unknown')}")
    total = 0
    for name in sorted(labels):
        indices = labels[name]
        if not isinstance(indices, list):
            continue
        total += len(indices)
        print(f"{name}: {len(indices)}")
    print(f"total labeled vertices: {total}")


if __name__ == "__main__":
    main()
