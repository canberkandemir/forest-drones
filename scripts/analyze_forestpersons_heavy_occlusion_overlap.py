#!/usr/bin/env python3
"""Analyze YOLO/Frozen-MVR complementarity from saved holdout predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from forestpersons import ForestPersonsDataset
from forestpersons.detection import box_iou
from forestpersons.evaluation import annotations_to_eval_ground_truth


VISIBILITIES = (20, 40, 70, 100)
COLORS = {"gt": "#54d66b", "yolo11s": "#ff5757", "frozen_mvr": "#40c4ff"}


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def failure_stage(detected: bool, best_saved_iou: float) -> str:
    """Classify a miss using saved post-NMS candidate coverage only."""
    if detected:
        return "detected"
    if best_saved_iou >= 0.50:
        return "iou50_candidate_not_operating_tp"
    if best_saved_iou >= 0.10:
        return "saved_candidate_localization_below_iou50"
    return "no_meaningful_saved_candidate_overlap"


def overlap_label(yolo_detected: bool, dino_detected: bool) -> str:
    if yolo_detected and dino_detected:
        return "both"
    if yolo_detected:
        return "yolo_only"
    if dino_detected:
        return "dino_only"
    return "neither"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {"all": rows}
    groups.update({str(vis): [row for row in rows if row["visibility"] == vis] for vis in VISIBILITIES})
    output: dict[str, Any] = {}
    for name, selected in groups.items():
        overlap = Counter(row["overlap"] for row in selected)
        denominator = len(selected)
        item: dict[str, Any] = {
            "ground_truth": denominator,
            "both": overlap["both"],
            "yolo_only": overlap["yolo_only"],
            "dino_only": overlap["dino_only"],
            "neither": overlap["neither"],
            "yolo_recall": None if not denominator else sum(row["yolo11s_detected"] for row in selected) / denominator,
            "frozen_mvr_recall": None if not denominator else sum(row["frozen_mvr_detected"] for row in selected) / denominator,
            "oracle_union_recall": None if not denominator else sum(row["overlap"] != "neither" for row in selected) / denominator,
        }
        for model in ("yolo11s", "frozen_mvr"):
            item[f"{model}_miss_stages"] = dict(Counter(
                row[f"{model}_failure_stage"] for row in selected if not row[f"{model}_detected"]
            ))
        output[name] = item
    return output


def load_predictions(path: Path) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        x, y, width, height = map(float, row["bbox"])
        result[int(row["image_id"])].append({
            "box": [x, y, x + width, y + height],
            "score": float(row["score"]),
        })
    return result


def best_prediction(rows: list[dict[str, Any]], gt_box: list[float]) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda row: box_iou(gt_box, row["box"]))


def choose_examples(rows: list[dict[str, Any]], per_category: int = 2) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    categories = ("both", "yolo_only", "dino_only", "neither")
    for category in categories:
        candidates = [row for row in rows if row["overlap"] == category and row["visibility"] in (20, 40)]
        candidates.sort(key=lambda row: (row["visibility"], -max(row["yolo11s_best_saved_iou"], row["frozen_mvr_best_saved_iou"])))
        for row in candidates:
            key = (row["image_id"], row["annotation_id"])
            if key not in used:
                chosen.append({**row, "gallery_category": category})
                used.add(key)
            if sum(item["gallery_category"] == category for item in chosen) >= per_category:
                break
    inaccurate = [
        row for row in rows
        if row["visibility"] in (20, 40)
        and row["overlap"] != "both"
        and (
            row["yolo11s_failure_stage"] == "saved_candidate_localization_below_iou50"
            or row["frozen_mvr_failure_stage"] == "saved_candidate_localization_below_iou50"
        )
    ]
    inaccurate.sort(key=lambda row: (row["visibility"], -max(row["yolo11s_best_saved_iou"], row["frozen_mvr_best_saved_iou"])))
    for row in inaccurate:
        key = (row["image_id"], row["annotation_id"])
        if key not in used:
            chosen.append({**row, "gallery_category": "inaccurate_box"})
            used.add(key)
        if sum(item["gallery_category"] == "inaccurate_box" for item in chosen) >= per_category:
            break
    return chosen


def crop_bounds(box: list[float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    radius = max(96.0, 3.0 * max(width, height))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = max(0, int(cx - radius)), max(0, int(cy - radius))
    right, bottom = min(image_size[0], int(cx + radius)), min(image_size[1], int(cy + radius))
    return left, top, right, bottom


def draw_box(draw: ImageDraw.ImageDraw, box: list[float], crop: tuple[int, int, int, int], scale: float, color: str, width: int = 3) -> None:
    left, top, _, _ = crop
    mapped = [(box[0] - left) * scale, (box[1] - top) * scale, (box[2] - left) * scale, (box[3] - top) * scale]
    draw.rectangle(mapped, outline=color, width=width)


def render_gallery(
    examples: list[dict[str, Any]], samples: dict[int, Any], gt_by_key: dict[tuple[int, int], Any],
    predictions: dict[str, dict[int, list[dict[str, Any]]]], output_dir: Path,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tiles, metadata = [], []
    font = ImageFont.load_default()
    for index, row in enumerate(examples, start=1):
        sample = samples[row["image_id"]]
        gt = gt_by_key[(row["image_id"], row["annotation_id"])]
        with Image.open(sample.image_path) as opened:
            image = opened.convert("RGB")
        crop = crop_bounds(gt.box, image.size)
        view = image.crop(crop)
        scale = 480.0 / max(view.width, view.height)
        view = view.resize((round(view.width * scale), round(view.height * scale)))
        canvas = Image.new("RGB", (500, 540), "#171717")
        canvas.paste(view, ((500 - view.width) // 2, 42))
        image_left = (500 - view.width) // 2
        adjusted_crop = (crop[0] - image_left / scale, crop[1] - 42 / scale, crop[2], crop[3])
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 7), f"{row['gallery_category']} | vis {row['visibility']} | image {row['image_id']} ann {row['annotation_id']}", fill="white", font=font)
        draw_box(draw, gt.box, adjusted_crop, scale, COLORS["gt"], 4)
        detail: dict[str, Any] = {"category": row["gallery_category"], "image_id": row["image_id"], "annotation_id": row["annotation_id"], "visibility": row["visibility"], "file_name": row["file_name"]}
        labels = []
        for model in ("yolo11s", "frozen_mvr"):
            candidate = best_prediction(predictions[model].get(row["image_id"], []), gt.box)
            if candidate is None:
                labels.append(f"{model}: none")
                continue
            iou = box_iou(gt.box, candidate["box"])
            draw_box(draw, candidate["box"], adjusted_crop, scale, COLORS[model], 3)
            labels.append(f"{model}: s={candidate['score']:.3f} IoU={iou:.3f}")
            detail[model] = {"score": candidate["score"], "iou": iou, "box": candidate["box"], "detected": row[f"{model}_detected"]}
        draw.text((8, 505), " | ".join(labels), fill="white", font=font)
        path = output_dir / f"{index:02d}_{row['gallery_category']}_img{row['image_id']}_ann{row['annotation_id']}.jpg"
        canvas.save(path, quality=92)
        tiles.append(canvas)
        metadata.append({**detail, "visualization": str(path)})

    sheet = Image.new("RGB", (1000, ((len(tiles) + 1) // 2) * 540), "#101010")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 2) * 500, (index // 2) * 540))
    sheet.save(output_dir / "contact_sheet.jpg", quality=92)
    html = ["<html><body style='background:#111;color:#eee;font-family:sans-serif'>", "<h1>ForestPersons heavy-occlusion overlap gallery</h1>", "<p>Green: GT; red: best saved YOLO candidate; cyan: best saved Frozen-MVR candidate. A displayed candidate is not necessarily an operating-point TP.</p>"]
    for item in metadata:
        name = Path(item["visualization"]).name
        html.append(f"<figure><img src='{name}' width='500'><figcaption>{item['category']} — {item['file_name']}</figcaption></figure>")
    html.append("</body></html>")
    (output_dir / "index.html").write_text("\n".join(html), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--per-gt", type=Path, required=True)
    parser.add_argument("--yolo-predictions", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)

    source_rows = list(csv.DictReader(args.per_gt.open(encoding="utf-8")))
    rows: list[dict[str, Any]] = []
    for source in source_rows:
        row: dict[str, Any] = {
            "image_id": int(source["image_id"]), "annotation_id": int(source["annotation_id"]),
            "file_name": source["file_name"], "visibility": int(source["visibility"]),
        }
        for model in ("yolo11s", "frozen_mvr"):
            row[f"{model}_detected"] = as_bool(source[f"{model}_detected"])
            row[f"{model}_best_saved_iou"] = float(source[f"{model}_best_saved_iou"])
            row[f"{model}_failure_stage"] = failure_stage(row[f"{model}_detected"], row[f"{model}_best_saved_iou"])
        row["overlap"] = overlap_label(row["yolo11s_detected"], row["frozen_mvr_detected"])
        rows.append(row)

    summary = summarize(rows)
    dataset = ForestPersonsDataset(args.root, split="val")
    wanted = {row["image_id"] for row in rows}
    samples = {int(sample.image_id): sample for sample in dataset.samples if int(sample.image_id) in wanted}
    gt_by_key = {}
    for image_id, sample in samples.items():
        for gt in annotations_to_eval_ground_truth(image_id, sample.annotations):
            gt_by_key[(image_id, int(gt.annotation_id))] = gt
    predictions = {"yolo11s": load_predictions(args.yolo_predictions), "frozen_mvr": load_predictions(args.frozen_predictions)}
    examples = choose_examples(rows)
    gallery = render_gallery(examples, samples, gt_by_key, predictions, args.output_dir / "gallery")

    (args.output_dir / "summary.json").write_text(json.dumps({"protocol": {"matching_iou": 0.5, "yolo_threshold": 0.04, "frozen_mvr_threshold": 0.59, "failure_attribution": "best saved post-NMS candidate; not raw proposal attribution"}, "visibility": summary, "gallery": gallery}, indent=2) + "\n", encoding="utf-8")
    summary_fields = ["visibility", "ground_truth", "both", "yolo_only", "dino_only", "neither", "yolo_recall", "frozen_mvr_recall", "oracle_union_recall"]
    with (args.output_dir / "visibility_overlap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields); writer.writeheader()
        for visibility in ("all", "20", "40", "70", "100"):
            writer.writerow({"visibility": visibility, **{key: summary[visibility][key] for key in summary_fields[1:]}})
    fieldnames = list(rows[0])
    with (args.output_dir / "per_gt_overlap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
