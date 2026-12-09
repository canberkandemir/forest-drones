import hashlib
import json
from pathlib import Path

import pytest

from forestpersons.statistical_validation import (
    RankedOutcome,
    bootstrap_copy_ids,
    froc_operating_point,
    froc_curve,
    partial_froc_area,
    folder_counts_at_threshold,
    manifest_inventory,
    paired_folder_samples,
    percentile_interval,
    prediction_inventory,
    sha256_file,
    verify_inputs,
    weighted_ap,
)


def _write_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_inventory_preserves_released_folder_counts() -> None:
    manifest = {"images": [
        {"image_id": 1, "file_name": "a/1.jpg", "folder": "a", "annotation_count": 2, "visibilities": [20, 40], "visibility_counts": {"20": 1, "40": 1}},
        {"image_id": 2, "file_name": "a/2.jpg", "folder": "a", "annotation_count": 2, "visibilities": [20], "visibility_counts": {"20": 2}},
        {"image_id": 3, "file_name": "b/3.jpg", "folder": "b", "annotation_count": 0, "visibilities": []},
    ]}
    result = manifest_inventory(manifest)
    assert result["images"] == 3
    assert result["folders"] == ["a", "b"]
    assert result["folder_image_counts"] == {"a": 2, "b": 1}
    assert result["manifest_ground_truth"] == 4
    assert result["visibility_counts"] == {20: 3, 40: 1}


def test_manifest_inventory_rejects_duplicate_image_ids() -> None:
    manifest = {"images": [
        {"image_id": 1, "file_name": "a/1.jpg"},
        {"image_id": 1, "file_name": "b/2.jpg"},
    ]}
    with pytest.raises(ValueError, match="duplicate image IDs"):
        manifest_inventory(manifest)


def test_prediction_inventory_reports_missing_and_unknown_images() -> None:
    rows = [
        {"image_id": 1, "bbox": [0, 0, 1, 1], "score": 0.2},
        {"image_id": 4, "bbox": [0, 0, 1, 1], "score": 0.3},
    ]
    result = prediction_inventory(rows, {1, 2})
    assert result["covered_images"] == 1
    assert result["missing_images"] == [2]
    assert result["unknown_image_ids"] == [4]


def test_verify_inputs_checks_hashes_population_and_prediction_coverage(tmp_path: Path) -> None:
    manifest = {"images": [
        {"image_id": 1, "file_name": "a/1.jpg", "folder": "a", "annotation_count": 1, "visibilities": [20]},
        {"image_id": 2, "file_name": "b/2.jpg", "folder": "b", "annotation_count": 1, "visibilities": [40]},
    ]}
    predictions = [
        {"image_id": 1, "bbox": [0, 0, 2, 2], "score": 0.25},
        {"image_id": 2, "bbox": [0, 0, 2, 2], "score": 0.5},
    ]
    manifest_sha = _write_json(tmp_path / "manifest.json", manifest)
    prediction_sha = _write_json(tmp_path / "predictions.json", predictions)
    config = {
        "phase": "test", "manifest": "manifest.json", "manifest_sha256": manifest_sha,
        "expected_images": 2, "expected_ground_truth": 2, "expected_folders": 2,
        "models": {"model": {
            "predictions": "predictions.json", "prediction_sha256": prediction_sha,
            "expected_saved_predictions": 2, "expected_minimum_score": 0.25,
        }},
    }
    config_path = tmp_path / "config.json"
    _write_json(config_path, config)
    result = verify_inputs(config_path, tmp_path)
    assert result["integrity"] == "PASS"
    assert result["models"]["model"]["maximum_score"] == 0.5
    assert sha256_file(tmp_path / "manifest.json") == manifest_sha


def test_paired_folder_sampling_is_reproducible_and_paired() -> None:
    first = paired_folder_samples(3, 5, 17)
    second = paired_folder_samples(3, 5, 17)
    assert (first == second).all()
    assert (first.sum(axis=1) == 3).all()


def test_repeated_folders_receive_unique_bootstrap_ids() -> None:
    ids = bootstrap_copy_ids([10, 11, 12], [0, 0, 1], __import__("numpy").array([2, 1]))
    assert len(ids) == 5
    assert len(set(ids)) == 5


def test_weighted_ap_repeated_folder_matches_explicit_replication() -> None:
    np = __import__("numpy")
    outcomes = [
        RankedOutcome(0.9, 0, 1, 20),
        RankedOutcome(0.8, 1, 0, None),
        RankedOutcome(0.7, 0, 1, 40),
    ]
    ap, recall = weighted_ap(outcomes, np.array([2, 1]), np.array([2, 1]))
    explicit = [outcomes[0], outcomes[0], outcomes[1], outcomes[2], outcomes[2]]
    explicit = [RankedOutcome(x.score, 0, x.true_positive, x.visibility) for x in explicit]
    explicit_ap, explicit_recall = weighted_ap(explicit, np.array([1]), np.array([5]))
    assert ap == pytest.approx(explicit_ap)
    assert recall == pytest.approx(explicit_recall)


def test_froc_ties_are_included_as_complete_score_groups() -> None:
    np = __import__("numpy")
    outcomes = [
        RankedOutcome(0.9, 0, 1, 20),
        RankedOutcome(0.8, 0, 0, None),
        RankedOutcome(0.8, 0, 1, 40),
    ]
    point = froc_operating_point(
        outcomes, np.array([1]), np.array([2]), np.array([2]),
        {20: np.array([1]), 40: np.array([1])}, 0.25,
    )
    assert point["threshold"] == pytest.approx(0.9)
    assert point["recall"] == pytest.approx(0.5)
    assert point["fp_per_image"] == 0.0


def test_froc_empty_predictions_and_percentile_interval() -> None:
    np = __import__("numpy")
    assert froc_operating_point([], np.array([1]), np.array([1]), np.array([1]), {}, 0.425) is None
    assert percentile_interval(np.arange(100), 0.95) == pytest.approx((2.475, 96.525))


def test_canonical_iou_grid_has_exact_lookup_keys() -> None:
    np = __import__("numpy")
    thresholds = tuple(round(float(value), 2) for value in np.arange(0.5, 0.951, 0.05))
    assert thresholds == (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    assert thresholds[5] == 0.75


def test_froc_curve_is_monotonic_and_partial_area_is_bounded() -> None:
    np = __import__("numpy")
    outcomes = [
        RankedOutcome(0.9, 0, 1, 20),
        RankedOutcome(0.8, 0, 0, None),
        RankedOutcome(0.8, 0, 1, 40),
        RankedOutcome(0.7, 0, 0, None),
    ]
    rows = froc_curve(
        outcomes, np.array([1]), np.array([2]), np.array([2]),
        {20: np.array([1]), 40: np.array([1])},
    )
    assert all(a["fp_per_image"] <= b["fp_per_image"] for a, b in zip(rows, rows[1:]))
    assert all(a["recall"] <= b["recall"] for a, b in zip(rows, rows[1:]))
    area = partial_froc_area(rows, 0.425)
    assert 0.0 <= area["normalized_area"] <= 1.0


def test_folder_counts_at_threshold_respects_ties_and_visibility() -> None:
    outcomes = [
        RankedOutcome(0.9, 0, 1, 20),
        RankedOutcome(0.8, 1, 0, None),
        RankedOutcome(0.8, 1, 1, 40),
        RankedOutcome(0.7, 0, 0, None),
    ]
    tp, fp, visibility = folder_counts_at_threshold(outcomes, 0.8, 2)
    assert tp.tolist() == [1, 1]
    assert fp.tolist() == [0, 1]
    assert visibility[20].tolist() == [1, 0]
    assert visibility[40].tolist() == [0, 1]
