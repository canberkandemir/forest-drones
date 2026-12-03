#!/usr/bin/env python3
"""Build same-image Phase 16A.12 severity grids from verified local galleries."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.gallery_dir.glob("*.jpg"), key=lambda path: ("clean" not in path.name, path.name))
    if not paths:
        raise FileNotFoundError(f"no gallery JPEGs in {args.gallery_dir}")
    images = [Image.open(path).convert("RGB") for path in paths]
    thumb_width = 640
    resized = []
    for image in images:
        height = round(image.height * thumb_width / image.width)
        resized.append(image.resize((thumb_width, height), Image.Resampling.LANCZOS))
    label_height = 34
    cell_height = max(image.height for image in resized) + label_height
    columns = 2
    rows = (len(resized) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * thumb_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for index, (path, image) in enumerate(zip(paths, resized, strict=True)):
        x = (index % columns) * thumb_width
        y = (index // columns) * cell_height
        label = path.stem.replace("__", " / ").replace("_", " ")
        draw.text((x + 8, y + 8), label, fill="black", font=font)
        canvas.paste(image, (x, y + label_height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, quality=92)
    print(args.output)


if __name__ == "__main__":
    main()
