#!/usr/bin/env python3
"""Audit rendered thermal intensities and create genuine preprocessing visuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from forestpersons.thermal_preprocessing import METHODS, ThermalPreprocessingConfig, preprocess_thermal


EXPERIMENT_METHODS = tuple(method for method in METHODS if method != "none")


def load_manifest(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["images"])


def resolve_path(root: Path, row: dict[str, object]) -> Path:
    file_name = Path(str(row["file_name"]))
    direct = root / file_name
    if direct.is_file():
        return direct
    nested = root / "images" / file_name
    if nested.is_file():
        return nested
    raise FileNotFoundError(file_name)


def summarize(paths: list[Path]) -> dict[str, object]:
    image_rows = []
    pooled = []
    for path in paths:
        with Image.open(path) as opened:
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
            gray = np.asarray(opened.convert("L"), dtype=np.uint8)
        pooled.append(gray.reshape(-1))
        image_rows.append({
            "file": str(path),
            "format": path.suffix.lower(),
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "mode_after_decode": "RGB",
            "channels_equal": bool(np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])),
            "minimum": int(gray.min()),
            "maximum": int(gray.max()),
            "mean": float(gray.mean()),
            "standard_deviation": float(gray.std()),
        })
    values = np.concatenate(pooled)
    return {
        "images": len(paths),
        "unique_dimensions": sorted({(row["width"], row["height"]) for row in image_rows}),
        "all_channels_equal": all(row["channels_equal"] for row in image_rows),
        "rendered_intensity": {
            "dtype": "uint8",
            "minimum": int(values.min()),
            "maximum": int(values.max()),
            "mean": float(values.mean()),
            "standard_deviation": float(values.std()),
            "percentiles": {str(q): float(np.percentile(values, q)) for q in (0, 1, 5, 50, 95, 99, 100)},
            "fraction_at_0": float(np.mean(values == 0)),
            "fraction_at_255": float(np.mean(values == 255)),
        },
        "per_image": image_rows,
    }


def create_visuals(paths: list[Path], output_dir: Path, label: str) -> None:
    selected = paths[:3]
    figure, axes = plt.subplots(
        len(selected),
        len(EXPERIMENT_METHODS),
        figsize=(3 * len(EXPERIMENT_METHODS), 3 * len(selected)),
    )
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_index, path in enumerate(selected):
        with Image.open(path) as opened:
            for column, method in enumerate(EXPERIMENT_METHODS):
                transformed = preprocess_thermal(opened, ThermalPreprocessingConfig(method=method))
                axes[row_index, column].imshow(transformed, cmap="gray", vmin=0, vmax=255)
                axes[row_index, column].axis("off")
                if row_index == 0:
                    axes[row_index, column].set_title(method)
    figure.suptitle(f"{label}: identical source images under deterministic transforms")
    figure.tight_layout()
    figure.savefig(output_dir / f"{label}_preprocessing_montage.png", dpi=140)
    plt.close(figure)

    with Image.open(paths[0]) as opened:
        figure, axis = plt.subplots(figsize=(9, 5))
        for method in EXPERIMENT_METHODS:
            values = np.asarray(
                preprocess_thermal(opened, ThermalPreprocessingConfig(method=method)).convert("L")
            ).reshape(-1)
            axis.hist(values, bins=64, range=(0, 255), histtype="step", density=True, label=method)
    axis.set_xlabel("Rendered intensity")
    axis.set_ylabel("Density")
    axis.legend(ncol=2)
    figure.tight_layout()
    figure.savefig(output_dir / f"{label}_intensity_histogram.png", dpi=140)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--pop-root", type=Path, required=True)
    parser.add_argument("--pop-manifest", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    results = {}
    for label, root, manifest in (
        ("forestpersons_ir", args.source_root, args.source_manifest),
        ("pop", args.pop_root, args.pop_manifest),
    ):
        rows = load_manifest(manifest)[: args.sample_count]
        paths = [resolve_path(root, row) for row in rows]
        results[label] = {
            "root": str(root.resolve()),
            "manifest": str(manifest.resolve()),
            "manifest_rows": len(load_manifest(manifest)),
            "sample": summarize(paths),
        }
        create_visuals(paths, args.output_dir, label)
    results["interpretation"] = (
        "Both corpora contain rendered 8-bit intensities, not calibrated radiometric temperature. "
        "All transforms preserve geometry and are evaluated as model-input preprocessing only."
    )
    (args.output_dir / "thermal_image_audit.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value["sample"]["rendered_intensity"] for key, value in results.items() if isinstance(value, dict)}, indent=2))


if __name__ == "__main__":
    main()
