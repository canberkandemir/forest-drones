from __future__ import annotations

import pytest

from forestpersons.forestbelongings import (
    acquisition_group,
    attribute_person_predictions,
    audit_coco,
    build_evaluation_manifest,
    hard_negative_labels,
    summarize_attributions,
)


def _payload(images: list[dict], annotations: list[dict] | None = None) -> dict:
    return {
        "images": images,
        "annotations": annotations or [],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 2, "name": "clothes"},
            {"id": 3, "name": "hat"},
            {"id": 4, "name": "gloves"},
            {"id": 5, "name": "bag"},
            {"id": 6, "name": "shoes"},
            {"id": 7, "name": "etc"},
        ],
    }


def test_acquisition_group_is_conservative_for_legacy_and_repeats() -> None:
    assert acquisition_group("001_FPV_top_20230925_forest") == "legacy_20230925_forest"
    assert acquisition_group("132_20260204_Valley_AM_Team1_EO_Belongings_Spot1_1") == (
        "20260204_valley_am_team1_eo_belongings_spot1"
    )
    assert acquisition_group("183_20260204_Valley_AM_Team1_EO_Belongings_Spot1_2") == (
        "20260204_valley_am_team1_eo_belongings_spot1"
    )


def test_manifest_marks_acquisition_group_leakage() -> None:
    train = _payload(
        [{"id": 1, "file_name": "132_20260204_Valley_AM_Team1_EO_Belongings_Spot1_1/a.jpg", "width": 10, "height": 10}]
    )
    validation = _payload(
        [
            {"id": 2, "file_name": "196_20260204_Valley_AM_Team1_EO_Belongings_Spot1_2/b.jpg", "width": 10, "height": 10},
            {"id": 3, "file_name": "089_20250829_Forest_PM_Team1_EO_Belongings_Spot1_1/c.jpg", "width": 10, "height": 10},
        ]
    )
    records, summary = build_evaluation_manifest(train, validation)
    by_id = {record["image_id"]: record for record in records}
    assert by_id[2]["primary_evaluation_eligible"] is False
    assert by_id[3]["primary_evaluation_eligible"] is True
    assert summary["excluded_records"] == 1


def test_audit_validates_boxes_and_crowd_separately() -> None:
    payload = _payload(
        [{"id": 1, "file_name": "001_FPV_top_20230925_forest/a.jpg", "width": 100, "height": 80}],
        [
            {"id": 1, "image_id": 1, "category_id": 2, "bbox": [1, 2, 10, 20], "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 5, "bbox": [5, 5, 10, 10], "iscrowd": 1},
            {"id": 3, "image_id": 1, "category_id": 6, "bbox": [0, 0, 0, 5], "iscrowd": 0},
        ],
    )
    audit = audit_coco(payload)
    assert audit["category_boxes_scored"] == {"clothes": 1}
    assert audit["category_boxes_crowd"] == {"bag": 1}
    assert audit["category_images"] == {"bag": 1, "clothes": 1, "shoes": 1}
    assert audit["invalid_boxes"] == 1


def test_attribution_is_one_to_one_and_preserves_ambiguity() -> None:
    result = attribute_person_predictions(
        [
            {"box": [0, 0, 10, 10], "score": 0.9},
            {"box": [1, 1, 9, 9], "score": 0.8},
            {"box": [20, 20, 30, 30], "score": 0.7},
            {"box": [40, 40, 50, 50], "score": 0.6},
        ],
        person_boxes=[[0, 0, 10, 10]],
        belongings=[{"box": [20, 20, 30, 30], "category": "bag"}],
        ignore_boxes=[[40, 40, 50, 50]],
    )
    assert [row["outcome"] for row in result] == [
        "person_tp",
        "ambiguous_or_other",
        "belonging_overlap_requires_review",
        "ignored_region",
    ]


def test_unreviewed_overlap_cannot_become_hard_negative() -> None:
    rows = [{"outcome": "belonging_overlap_requires_review"}]
    with pytest.raises(ValueError, match="unreviewed"):
        hard_negative_labels(rows)
    rows[0]["review_status"] = "confirmed_belonging_no_person"
    assert hard_negative_labels(rows) == [0]

    with pytest.raises(ValueError, match="scores"):
        attribute_person_predictions(
            [{"box": [0, 0, 2, 2], "score": 1.1}], [], [], []
        )


def test_summary_never_promotes_overlap_candidates_to_confirmed_fp() -> None:
    summary = summarize_attributions(
        [
            {"outcome": "person_tp", "score": 0.9},
            {
                "outcome": "belonging_overlap_requires_review",
                "belonging_category": "bag",
                "score": 0.8,
            },
        ],
        images=2,
        person_ground_truth=2,
    )
    assert summary["person_recall"] == 0.5
    assert summary["belonging_overlap_candidates_by_class"]["bag"]["candidate_overlaps"] == 1
    assert summary["confirmed_belonging_false_positives"] is None


def test_summary_aggregates_unique_objects_and_different_sizes() -> None:
    rows = [
        {
            "outcome": "belonging_overlap_requires_review", "belonging_category": "bag",
            "belonging_annotation_id": 8, "belonging_area_px2": 400, "score": 0.9,
        },
        {
            "outcome": "belonging_overlap_requires_review", "belonging_category": "bag",
            "belonging_annotation_id": 8, "belonging_area_px2": 400, "score": 0.8,
        },
        {
            "outcome": "belonging_overlap_requires_review", "belonging_category": "bag",
            "belonging_annotation_id": 9, "belonging_area_px2": 10_000, "score": 0.7,
        },
    ]
    summary = summarize_attributions(
        rows, images=2, person_ground_truth=0, belonging_object_counts={"bag": 4}
    )
    bag = summary["belonging_overlap_candidates_by_class"]["bag"]
    assert bag["candidate_overlaps"] == 3
    assert bag["unique_overlapped_objects"] == 2
    assert bag["unique_object_overlap_fraction"] == 0.5
    assert bag["candidate_overlaps_by_object_size"] == {"small": 2, "large": 1}
