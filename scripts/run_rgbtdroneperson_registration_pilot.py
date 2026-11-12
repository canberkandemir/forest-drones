#!/usr/bin/env python3
"""Bounded image-only RGB-to-thermal registration pilot.

Selection and transforms use pixels only.  Existing matched annotations are
loaded only after a method is locked on development content scores, and are
used solely for held-out geometric diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from forestpersons.rgbt_registration import (  # noqa: E402
    RegistrationResult,
    box_iou_xywh,
    content_score,
    feature_translation,
    local_patch_registration,
    mutual_information_translation,
    phase_translation,
    robust_global_registration,
    transform_points_local,
    transform_xywh,
    warp_global,
    warp_local,
)

DEFAULT_PAIRS = Path("/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/validation_20261104_rerun1/pairs_all.jsonl")
DEFAULT_MATCHES = Path("/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/validation_20261104_rerun1/alignment_matches.csv")
DEFAULT_VISIBLE_LABELS = Path("/Users/canberk/Desktop/LogXY/data/rgbt_dronesperson/sub_train_visible.json")
DEFAULT_OUTPUT = Path("/Users/canberk/Desktop/LogXY/outputs/rgbtdroneperson/registration_pilot_20261105")
METHODS = ("identity", "phase_translation", "mutual_information_translation", "feature_translation", "feature_affine", "feature_homography", "local_patch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--alignment-matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--visible-labels", type=Path, default=DEFAULT_VISIBLE_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pair-count", type=int, default=24)
    parser.add_argument("--fit-scale", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261105)
    return parser.parse_args()


def load_records(path: Path, allowed_names: set[str]) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == "train" and row["filename"] in allowed_names:
                records.append(row)
    return sorted(records, key=lambda row: row["filename"])


def select_uniform(records: list[dict], count: int) -> list[dict]:
    if count > len(records):
        raise ValueError(f"requested {count} from only {len(records)} compatible pairs")
    indices = np.linspace(0, len(records) - 1, count, dtype=int)
    if len(set(indices.tolist())) != count:
        raise RuntimeError("uniform selection produced duplicate indices")
    return [records[int(index)] for index in indices]


def image(path: str, scale: float = 1.0) -> np.ndarray:
    loaded = Image.open(path).convert("RGB")
    if scale != 1.0:
        loaded = loaded.resize((round(loaded.width * scale), round(loaded.height * scale)), Image.Resampling.BILINEAR)
    return np.asarray(loaded)


def lift_result(result: RegistrationResult, scale: float) -> RegistrationResult:
    scaling = np.diag([scale, scale, 1.0])
    matrix = np.linalg.inv(scaling) @ result.matrix @ scaling
    source = None if result.source_points is None else result.source_points / scale
    target = None if result.target_points is None else result.target_points / scale
    return RegistrationResult(result.method, result.success, matrix, result.reason, result.content_score_before, result.content_score_after, source, target, result.match_scores)


def estimate_all(rgb_small: np.ndarray, thermal_small: np.ndarray, seed: int) -> dict[str, RegistrationResult]:
    identity_before = content_score(thermal_small, rgb_small)
    methods = {
        "identity": RegistrationResult("identity", True, np.eye(3), content_score_before=identity_before, content_score_after=identity_before),
        "phase_translation": phase_translation(rgb_small, thermal_small, max_shift=20),
        "mutual_information_translation": mutual_information_translation(rgb_small, thermal_small, max_shift=16, coarse_step=4),
        "feature_translation": feature_translation(rgb_small, thermal_small),
        "feature_affine": robust_global_registration(rgb_small, thermal_small, "affine", seed),
        "feature_homography": robust_global_registration(rgb_small, thermal_small, "homography", seed),
        "local_patch": local_patch_registration(rgb_small, thermal_small),
    }
    local = methods["local_patch"]
    if local.success:
        warped, valid = warp_local(rgb_small, local, thermal_small.shape[:2])
        local.content_score_before = identity_before
        local.content_score_after = content_score(thermal_small, warped, valid)
        if not np.isfinite(local.content_score_after) or local.content_score_after <= identity_before:
            local.success = False
            local.reason = "content score did not improve"
    return methods


def map_box(box: list[float], result: RegistrationResult) -> list[float]:
    if result.method != "local_patch":
        return transform_xywh(box, result.matrix)
    x, y, width, height = map(float, box)
    points = np.array([[x, y], [x + width, y], [x, y + height], [x + width, y + height]])
    mapped = transform_points_local(points, result)
    lower, upper = mapped.min(axis=0), mapped.max(axis=0)
    return [float(lower[0]), float(lower[1]), float(upper[0] - lower[0]), float(upper[1] - lower[1])]


def center_distance(first: list[float], second: list[float]) -> float:
    ax, ay, aw, ah = map(float, first)
    bx, by, bw, bh = map(float, second)
    return float(np.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2))


def summarize(values: list[float]) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=float)
    return {"count": int(len(array)), "median": float(np.median(array)) if len(array) else None, "mean": float(np.mean(array)) if len(array) else None, "p95": float(np.percentile(array, 95)) if len(array) else None}


def diagnostic_rows(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["thermal_bbox"] = json.loads(row["thermal_bbox"])
            row["visible_bbox"] = json.loads(row["visible_bbox"])
            grouped[row["filename"]].append(row)
    return grouped


def overlay_panel(rgb: np.ndarray, thermal: np.ndarray, warped: np.ndarray, filename: str, method: str) -> Image.Image:
    def normalize(array: np.ndarray) -> np.ndarray:
        gray = np.asarray(Image.fromarray(array.astype(np.uint8)).convert("L"), dtype=np.float32)
        lo, hi = np.percentile(gray, [1, 99])
        return np.clip((gray - lo) * 255 / max(float(hi - lo), 1e-6), 0, 255).astype(np.uint8)

    rgb_gray, thermal_gray, warped_gray = normalize(rgb), normalize(thermal), normalize(warped)
    before = np.stack([thermal_gray, rgb_gray, np.zeros_like(rgb_gray)], axis=-1)
    after = np.stack([thermal_gray, warped_gray, np.zeros_like(warped_gray)], axis=-1)
    tiles = [rgb, thermal, before, after]
    panel = Image.new("RGB", (640 * 4, 548), "black")
    for index, tile in enumerate(tiles):
        panel.paste(Image.fromarray(tile.astype(np.uint8)), (index * 640, 36))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 8), f"{filename} | RGB | thermal | before overlay | {method} after overlay", fill="white")
    return panel


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    visible_payload = json.loads(args.visible_labels.read_text(encoding="utf-8"))
    allowed = {row["file_name"] for row in visible_payload["images"]}
    selected = select_uniform(load_records(args.pairs, allowed), args.pair_count)
    # Numeric-sequence-uniform, image-only selection. No boxes or model outputs.
    roles = {row["filename"]: ("development" if index % 2 == 0 else "heldout") for index, row in enumerate(selected)}
    results: dict[str, dict[str, RegistrationResult]] = {}
    pair_rows: list[dict] = []
    native_images: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for pair_index, row in enumerate(selected):
        rgb_native, thermal_native = image(row["visible_path"]), image(row["thermal_path"])
        native_images[row["filename"]] = (rgb_native, thermal_native)
        rgb_small, thermal_small = image(row["visible_path"], args.fit_scale), image(row["thermal_path"], args.fit_scale)
        started = time.perf_counter()
        fitted = estimate_all(rgb_small, thermal_small, args.seed + pair_index)
        elapsed = time.perf_counter() - started
        results[row["filename"]] = {name: lift_result(result, args.fit_scale) for name, result in fitted.items()}
        for name, result in fitted.items():
            pair_rows.append({
                "filename": row["filename"], "role": roles[row["filename"]], "method": name,
                "success": result.success, "reason": result.reason,
                "content_before": result.content_score_before, "content_after": result.content_score_after,
                "content_gain": None if result.content_score_after is None else result.content_score_after - (result.content_score_before or 0.0),
                "matrix_native": json.dumps(results[row["filename"]][name].matrix.tolist()),
                "match_count": 0 if result.source_points is None else len(result.source_points),
                "seconds_all_methods_for_pair": elapsed,
            })
        print(f"{pair_index + 1:02d}/{len(selected)} {row['filename']} {elapsed:.2f}s")

    # Lock one method using development image-content outcomes only.
    development = [row for row in pair_rows if row["role"] == "development" and row["method"] != "identity"]
    selection = []
    for method in METHODS[1:]:
        rows = [row for row in development if row["method"] == method]
        success = [row for row in rows if row["success"]]
        selection.append({"method": method, "success_rate": len(success) / len(rows), "median_content_gain": float(np.median([row["content_gain"] for row in success])) if success else None})
    eligible = [row for row in selection if row["success_rate"] >= 0.8]
    selected_method = max(eligible, key=lambda row: float(row["median_content_gain"]))["method"] if eligible else None

    # Only now load annotation correspondences; diagnostics are held-out only.
    annotations = diagnostic_rows(args.alignment_matches)
    match_rows: list[dict] = []
    heldout_names = [row["filename"] for row in selected if roles[row["filename"]] == "heldout"]
    for filename in heldout_names:
        for method in METHODS:
            result = results[filename][method]
            if not result.success:
                continue
            for match in annotations.get(filename, []):
                mapped = map_box(match["visible_bbox"], result)
                match_rows.append({"filename": filename, "method": method, "category": match["category"], "thermal_annotation_id": match["thermal_annotation_id"], "visible_annotation_id": match["visible_annotation_id"], "center_error_before": center_distance(match["visible_bbox"], match["thermal_bbox"]), "center_error_after": center_distance(mapped, match["thermal_bbox"]), "iou_before": box_iou_xywh(match["visible_bbox"], match["thermal_bbox"]), "iou_after": box_iou_xywh(mapped, match["thermal_bbox"]), "mapped_visible_bbox": json.dumps(mapped)})

    summaries = {}
    for method in METHODS:
        heldout_pairs = [row for row in pair_rows if row["role"] == "heldout" and row["method"] == method]
        rows = [row for row in match_rows if row["method"] == method]
        summaries[method] = {"pair_success": sum(bool(row["success"]) for row in heldout_pairs), "pair_total": len(heldout_pairs), "center_before": summarize([row["center_error_before"] for row in rows]), "center_after": summarize([row["center_error_after"] for row in rows]), "iou_before": summarize([row["iou_before"] for row in rows]), "iou_after": summarize([row["iou_after"] for row in rows])}

    locked = summaries.get(selected_method, {}) if selected_method else {}
    locked_center = locked.get("center_after", {})
    go = bool(selected_method and locked.get("pair_success", 0) / max(locked.get("pair_total", 1), 1) >= 0.8 and locked_center.get("median") is not None and locked_center["median"] <= 4.0 and locked_center["p95"] <= 8.0 and locked_center["median"] < locked["center_before"]["median"])
    decision = "GO" if go else "NO-GO"

    with (args.output_dir / "pair_method_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0])); writer.writeheader(); writer.writerows(pair_rows)
    with (args.output_dir / "heldout_annotation_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(match_rows[0])); writer.writeheader(); writer.writerows(match_rows)
    manifest = [{"filename": row["filename"], "role": roles[row["filename"]], "visible_path": row["visible_path"], "thermal_path": row["thermal_path"]} for row in selected]
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    visual_method = max(selection, key=lambda row: (row["success_rate"], row["median_content_gain"] or -1.0))["method"]
    payload = {"protocol": {"selection": "24 filenames uniformly spaced over sorted 1013 official-train RGB-labeled pairs; annotations and detections unused", "development": "even selected positions; method locked using image-content success/gain only", "heldout": "odd selected positions; annotations loaded only after method lock", "fit_scale": args.fit_scale, "coordinate_frame": "forward RGB-to-thermal native 640x512", "go_gate": "success>=80%, heldout diagnostic median center residual<=4px and p95<=8px, both improved from identity", "scene_independence": "unverified; dataset has no scene/flight IDs"}, "development_selection": selection, "locked_method": selected_method, "visualization_method": visual_method, "heldout_summaries": summaries, "decision": decision, "limitations": ["matched boxes are a diagnostic proxy, not independent landmarks", "object motion/parallax and modality-specific boxes limit any global transform", "content-objective improvement alone is not geometric validation"]}
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if visual_method:
        visual_names = [filename for filename in heldout_names if results[filename][visual_method].success][:6]
        gallery = Image.new("RGB", (2560, 548 * len(visual_names)), "black")
        for index, filename in enumerate(visual_names):
            rgb_native, thermal_native = native_images[filename]
            result = results[filename][visual_method]
            warped, _ = (warp_local(rgb_native, result, thermal_native.shape[:2]) if result.method == "local_patch" else warp_global(rgb_native, result.matrix, thermal_native.shape[:2]))
            gallery.paste(overlay_panel(rgb_native, thermal_native, warped, filename, f"{visual_method} (visual only; no method passed lock gate)"), (0, index * 548))
        gallery.save(args.output_dir / "before_after_gallery.jpg", quality=92)
    print(json.dumps({"output": str(args.output_dir), "locked_method": selected_method, "decision": decision, "heldout": locked}, indent=2))


if __name__ == "__main__":
    main()
