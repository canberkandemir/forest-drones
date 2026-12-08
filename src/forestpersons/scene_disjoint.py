"""Deterministic group-isolated partitions and scene-level diagnostics."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def verified_group(item: dict[str, Any]) -> str:
    """Return the released sequence-folder identifier without inferring identity."""

    file_name = str(item["file_name"])
    folder = str(item.get("folder") or Path(file_name).parts[0])
    if not folder or folder == "." or "/" in folder:
        raise ValueError(f"Invalid sequence folder for {file_name}: {folder!r}")
    return folder


def stable_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def group_items(items: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[verified_group(item)].append(dict(item))
    return {key: sorted(value, key=lambda row: str(row["file_name"])) for key, value in grouped.items()}


def _shuffle_group(items: list[dict[str, Any]], seed: int, group: str) -> list[dict[str, Any]]:
    rows = list(items)
    group_seed = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:16], 16)
    random.Random(group_seed).shuffle(rows)
    return rows


def _distribution(items: Iterable[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    image_count = 0
    instance_count = 0
    for item in items:
        image_count += 1
        counts[f"season:{item.get('season', 'missing')}"] += 1
        for value in item.get("visibilities", []):
            counts[f"visibility:{int(value)}"] += 1
            instance_count += 1
        for value in item.get("poses", []):
            counts[f"pose:{value}"] += 1
    counts["__images"] = image_count
    counts["__instances"] = instance_count
    return counts


def _distance(first: Counter[str], second: Counter[str]) -> float:
    keys = {key for key in set(first) | set(second) if not key.startswith("__")}
    first_images = max(first["__images"], 1)
    second_images = max(second["__images"], 1)
    categorical = sum(
        abs(first[key] / first_images - second[key] / second_images) for key in keys
    )
    first_density = first["__instances"] / first_images
    second_density = second["__instances"] / second_images
    return categorical + 2.0 * abs(first_density - second_density)


def _sample_groups(
    grouped: dict[str, list[dict[str, Any]]],
    groups: list[str],
    images_per_group: int,
    seed: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for group in sorted(groups):
        selected.extend(_shuffle_group(grouped[group], seed, group)[:images_per_group])
    return sorted(selected, key=lambda row: str(row["file_name"]))


def construct_controlled_partitions(
    items: list[dict[str, Any]],
    *,
    seed: int,
    evaluation_groups: int = 20,
    overlap_train_per_group: int = 20,
    evaluation_per_group: int = 10,
    calibration_groups: int = 10,
    calibration_per_group: int = 10,
    disjoint_train_groups: int = 20,
    disjoint_train_per_group: int = 20,
    balance_trials: int = 2000,
) -> dict[str, Any]:
    """Build matched train400 arms, independent calibration100 and evaluation200.

    The image-disjoint arm intentionally shares verified sequence folders with
    evaluation. The primary arm has no folder overlap. Exact image isolation is
    enforced for every partition.
    """

    grouped = group_items(items)
    needed_eval = overlap_train_per_group + evaluation_per_group
    eval_candidates = sorted(key for key, value in grouped.items() if len(value) >= needed_eval)
    if len(eval_candidates) < evaluation_groups:
        raise ValueError("Insufficient groups for the image-disjoint diagnostic")
    rng = random.Random(seed)
    rng.shuffle(eval_candidates)
    eval_groups = sorted(eval_candidates[:evaluation_groups])

    overlap_train: list[dict[str, Any]] = []
    evaluation: list[dict[str, Any]] = []
    for group in eval_groups:
        shuffled = _shuffle_group(grouped[group], seed, group)
        overlap_train.extend(shuffled[:overlap_train_per_group])
        evaluation.extend(shuffled[overlap_train_per_group:needed_eval])

    calibration_candidates = sorted(
        key for key, value in grouped.items()
        if key not in eval_groups and len(value) >= calibration_per_group
    )
    rng.shuffle(calibration_candidates)
    calibration_group_ids = sorted(calibration_candidates[:calibration_groups])
    calibration = _sample_groups(
        grouped, calibration_group_ids, calibration_per_group, seed + 1
    )

    train_candidates = sorted(
        key for key, value in grouped.items()
        if key not in set(eval_groups) | set(calibration_group_ids)
        and len(value) >= disjoint_train_per_group
    )
    if len(train_candidates) < disjoint_train_groups:
        raise ValueError("Insufficient groups for scene-disjoint training")
    target_distribution = _distribution(overlap_train)
    target_group_seasons = Counter(
        str(grouped[group][0].get("season", "missing")) for group in eval_groups
    )
    train_groups_by_season: dict[str, list[str]] = defaultdict(list)
    for group in train_candidates:
        train_groups_by_season[str(grouped[group][0].get("season", "missing"))].append(group)
    season_match_supported = all(
        len(train_groups_by_season[season]) >= count
        for season, count in target_group_seasons.items()
    )
    best: tuple[float, tuple[str, ...], list[dict[str, Any]]] | None = None
    for _ in range(balance_trials):
        if season_match_supported:
            sampled = [
                group
                for season, count in sorted(target_group_seasons.items())
                for group in rng.sample(train_groups_by_season[season], count)
            ]
            candidate_groups = tuple(sorted(sampled))
        else:
            candidate_groups = tuple(sorted(rng.sample(train_candidates, disjoint_train_groups)))
        candidate_items = _sample_groups(
            grouped, list(candidate_groups), disjoint_train_per_group, seed + 2
        )
        score = _distance(target_distribution, _distribution(candidate_items))
        proposal = (score, candidate_groups, candidate_items)
        if best is None or proposal[:2] < best[:2]:
            best = proposal
    assert best is not None
    balance_score, scene_train_groups, scene_train = best

    partitions = {
        "image_disjoint_train400": sorted(overlap_train, key=lambda row: str(row["file_name"])),
        "scene_disjoint_train400": scene_train,
        "calibration100": calibration,
        "locked_evaluation200": sorted(evaluation, key=lambda row: str(row["file_name"])),
    }
    name_sets = {
        name: {str(item["file_name"]) for item in rows} for name, rows in partitions.items()
    }
    for first, first_names in name_sets.items():
        for second, second_names in name_sets.items():
            if first < second and first_names & second_names:
                raise ValueError(f"Exact image overlap: {first} and {second}")
    group_sets = {
        name: {verified_group(item) for item in rows} for name, rows in partitions.items()
    }
    if group_sets["scene_disjoint_train400"] & group_sets["locked_evaluation200"]:
        raise ValueError("Primary training and evaluation groups overlap")
    if group_sets["calibration100"] & (
        group_sets["image_disjoint_train400"]
        | group_sets["scene_disjoint_train400"]
        | group_sets["locked_evaluation200"]
    ):
        raise ValueError("Calibration groups are not independent")
    if group_sets["image_disjoint_train400"] != group_sets["locked_evaluation200"]:
        raise ValueError("Diagnostic arm must use the evaluation groups")

    return {
        "seed": seed,
        "group_definition": "first released file_name path component (sequence folder)",
        "partitions": partitions,
        "groups": {name: sorted(values) for name, values in group_sets.items()},
        "balance_score": balance_score,
        "partition_digest": stable_digest(
            {name: sorted(values) for name, values in name_sets.items()}
        ),
    }


def overlap_matrix(partitions: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for first_name, first_items in partitions.items():
        first_files = {str(item["file_name"]) for item in first_items}
        first_ids = {int(item["image_id"]) for item in first_items}
        first_groups = {verified_group(item) for item in first_items}
        for second_name, second_items in partitions.items():
            second_files = {str(item["file_name"]) for item in second_items}
            second_ids = {int(item["image_id"]) for item in second_items}
            second_groups = {verified_group(item) for item in second_items}
            rows.append({
                "partition_a": first_name,
                "partition_b": second_name,
                "filename_overlap": len(first_files & second_files),
                "image_id_overlap": len(first_ids & second_ids),
                "group_overlap": len(first_groups & second_groups),
            })
    return rows


def generalization_gap(image_disjoint: dict[str, float], scene_disjoint: dict[str, float]) -> dict[str, float]:
    keys = ("AP", "AP75", "recall", "R20", "R40", "FP_per_image")
    return {key: float(scene_disjoint[key]) - float(image_disjoint[key]) for key in keys}


def aggregate_group_counts(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Pool group-level detection counts without treating frames as independent."""

    values = list(rows)
    gt = sum(int(row["ground_truth"]) for row in values)
    tp = sum(int(row["true_positives"]) for row in values)
    fp = sum(int(row["false_positives"]) for row in values)
    images = sum(int(row["images"]) for row in values)
    return {
        "ground_truth": gt,
        "true_positives": tp,
        "false_positives": fp,
        "recall": tp / gt if gt else 0.0,
        "fp_per_image": fp / images if images else 0.0,
    }


def bootstrap_group_gap(
    image_rows: list[dict[str, Any]],
    scene_rows: list[dict[str, Any]],
    *,
    seed: int,
    iterations: int = 2000,
) -> dict[str, dict[str, float]]:
    """Paired group bootstrap for scene-minus-image recall and FP/image gaps."""

    image_by_group = {str(row["group"]): row for row in image_rows}
    scene_by_group = {str(row["group"]): row for row in scene_rows}
    groups = sorted(set(image_by_group) & set(scene_by_group))
    if not groups:
        raise ValueError("No paired groups for bootstrap")
    rng = np.random.default_rng(seed)
    gaps: dict[str, list[float]] = {"recall": [], "fp_per_image": []}
    for _ in range(iterations):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        image = aggregate_group_counts([image_by_group[str(group)] for group in sampled])
        scene = aggregate_group_counts([scene_by_group[str(group)] for group in sampled])
        for metric in gaps:
            gaps[metric].append(float(scene[metric] - image[metric]))
    return {
        metric: {
            "estimate": float(np.mean(values)),
            "ci95_low": float(np.quantile(values, 0.025)),
            "ci95_high": float(np.quantile(values, 0.975)),
            "iterations": iterations,
            "unit": "verified sequence folder",
        }
        for metric, values in gaps.items()
    }
