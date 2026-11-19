from __future__ import annotations

import json
from pathlib import Path

import pytest

from forestpersons.forestbelongings_review import (
    LogisticCandidateFilter,
    ReviewStore,
    build_bulk_reviews,
    build_verified_candidate_dataset,
    load_review_cases,
    stable_detection_id,
    validate_group_isolation,
)


def _case(image_id: int = 10) -> dict:
    return {
        "detection_id": stable_detection_id("frozen", image_id, [1, 2, 11, 22], 0.75),
        "image_id": image_id,
        "model_id": "frozen",
        "acquisition_group": "scene_a",
        "box_xyxy": [1, 2, 11, 22],
        "score": 0.75,
    }


def test_stable_detection_id_is_deterministic_and_model_specific() -> None:
    first = stable_detection_id("frozen", 1, [0, 0, 10, 20], 0.7)
    assert first == stable_detection_id("frozen", 1, [0, 0, 10, 20], 0.7)
    assert first != stable_detection_id("lora", 1, [0, 0, 10, 20], 0.7)


def test_review_store_validates_and_resumes_atomically(tmp_path: Path) -> None:
    case = _case()
    store = ReviewStore(tmp_path / "reviews.json", [case["detection_id"]])
    review = {
        "detection_id": case["detection_id"], "label": "ambiguous",
        "reviewer": "reviewer-1", "timestamp": "2026-11-19T10:00:00+01:00",
        "notes": "occluded",
    }
    store.save_one(review)
    assert store.load()[case["detection_id"]]["notes"] == "occluded"
    with pytest.raises(ValueError, match="invalid review label"):
        store.save_one({**review, "label": "negative"}, allow_overwrite=True)


def test_bulk_review_records_one_method_and_does_not_claim_individual_review(
    tmp_path: Path,
) -> None:
    cases = [_case(1), _case(2), _case(3)]
    store = ReviewStore(tmp_path / "reviews.json", [case["detection_id"] for case in cases])
    bulk = build_bulk_reviews(
        [case["detection_id"] for case in cases],
        label="other_confirmed_false_positive", reviewer="reviewer-1",
        timestamp="2026-11-19T12:00:00+00:00", notes="one bulk decision",
    )
    saved = store.save_many(bulk)
    assert len(saved) == 3
    assert {review["method"] for review in saved} == {"bulk_select_all"}
    assert {review["bulk_labeling_method"] for review in saved} == {
        "select_all_single_confirmation"
    }
    assert {review["bulk_scope_size"] for review in saved} == {3}
    assert len({review["bulk_operation_id"] for review in saved}) == 1


@pytest.mark.parametrize("label", ["confirmed_person", "ignore_crowd", "not_a_label"])
def test_bulk_review_rejects_labels_outside_explicit_bulk_set(label: str) -> None:
    with pytest.raises(ValueError, match="not allowed for bulk review"):
        build_bulk_reviews(
            [_case()["detection_id"]], label=label, reviewer="r",
            timestamp="2026-11-19T12:00:00+00:00",
        )


def test_bulk_review_never_silently_overwrites_and_individual_correction_can(
    tmp_path: Path,
) -> None:
    cases = [_case(1), _case(2)]
    store = ReviewStore(tmp_path / "reviews.json", [case["detection_id"] for case in cases])
    original = {
        "detection_id": cases[0]["detection_id"], "label": "ambiguous",
        "reviewer": "r", "timestamp": "2026-11-19T12:00:00+00:00", "notes": "",
        "method": "individual",
    }
    store.save_one(original)
    bulk = build_bulk_reviews(
        [case["detection_id"] for case in cases],
        label="confirmed_belonging_false_positive", reviewer="r",
        timestamp="2026-11-19T12:01:00+00:00",
    )
    with pytest.raises(ValueError, match="would overwrite 1 existing"):
        store.save_many(bulk)
    assert store.load() == {cases[0]["detection_id"]: {**original, "method": "individual"}}
    corrected = {**original, "label": "other_confirmed_false_positive",
                 "method": "individual_correction"}
    store.save_one(corrected, allow_overwrite=True)
    assert store.load()[cases[0]["detection_id"]]["label"] == corrected["label"]


def test_bulk_review_can_preserve_existing_identical_labels_without_overwrite(
    tmp_path: Path,
) -> None:
    cases = [_case(1), _case(2)]
    store = ReviewStore(tmp_path / "reviews.json", [case["detection_id"] for case in cases])
    original = {
        "detection_id": cases[0]["detection_id"],
        "label": "confirmed_belonging_false_positive", "reviewer": "first-reviewer",
        "timestamp": "2026-11-19T12:00:00+00:00", "notes": "individual",
        "method": "individual",
    }
    store.save_one(original)
    bulk = build_bulk_reviews(
        [case["detection_id"] for case in cases],
        label="confirmed_belonging_false_positive", reviewer="bulk-reviewer",
        timestamp="2026-11-19T12:01:00+00:00",
    )
    saved = store.save_many(bulk, preserve_identical=True)
    assert [review["detection_id"] for review in saved] == [cases[1]["detection_id"]]
    reviews = store.load()
    assert reviews[cases[0]["detection_id"]]["reviewer"] == "first-reviewer"
    assert reviews[cases[0]["detection_id"]]["method"] == "individual"
    assert reviews[cases[1]["detection_id"]]["method"] == "bulk_select_all"


def test_review_package_loader_requires_stable_unique_identity(tmp_path: Path) -> None:
    case = _case()
    case["review_image"] = "case.jpg"
    path = tmp_path / "cases.json"
    path.write_text(
        __import__("json").dumps({"schema_version": 1, "cases": [case]}),
        encoding="utf-8",
    )
    assert load_review_cases(path)[0]["detection_id"] == case["detection_id"]
    path.write_text(
        __import__("json").dumps({"schema_version": 1, "cases": [case, case]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate detection_id"):
        load_review_cases(path)


def test_ambiguous_and_crowd_are_excluded_from_verified_dataset() -> None:
    cases = [_case(1), _case(2), _case(3)]
    labels = ["confirmed_person", "ambiguous", "ignore_crowd"]
    reviews = {
        case["detection_id"]: {
            "detection_id": case["detection_id"], "label": label,
            "reviewer": "r", "timestamp": "t", "notes": "",
        }
        for case, label in zip(cases, labels)
    }
    dataset = build_verified_candidate_dataset(
        cases, reviews, protected_evaluation_image_ids=set(), purpose="training"
    )
    assert len(dataset["records"]) == 1
    assert dataset["records"][0]["binary_person_label"] == 1
    assert dataset["excluded_counts"] == {"ambiguous": 1, "ignore_crowd": 1}


def test_held_out_phase10b_cases_cannot_become_training_or_calibration_data() -> None:
    case = _case(99)
    review = {
        case["detection_id"]: {
            "detection_id": case["detection_id"],
            "label": "confirmed_belonging_false_positive",
            "reviewer": "r", "timestamp": "t", "notes": "",
        }
    }
    for purpose in ("training", "calibration"):
        with pytest.raises(ValueError, match="held-out Phase 10B"):
            build_verified_candidate_dataset(
                [case], review, protected_evaluation_image_ids={99}, purpose=purpose
            )
    qualitative = build_verified_candidate_dataset(
        [case], review, protected_evaluation_image_ids={99}, purpose="qualitative_evaluation"
    )
    assert len(qualitative["records"]) == 1


def test_official_train_id_collision_is_not_mistaken_for_protected_val() -> None:
    case = {**_case(99), "official_split": "train"}
    review = {
        case["detection_id"]: {
            "detection_id": case["detection_id"],
            "label": "confirmed_person", "reviewer": "r",
            "timestamp": "t", "notes": "",
        }
    }
    dataset = build_verified_candidate_dataset(
        [case], review, protected_evaluation_image_ids={99}, purpose="training"
    )
    assert dataset["records"][0]["official_split"] == "train"


def test_duplicate_conflicts_and_group_leakage_are_rejected() -> None:
    case = _case()
    with pytest.raises(ValueError, match="conflicting duplicate"):
        build_verified_candidate_dataset(
            [case, {**case, "score": 0.1}], {},
            protected_evaluation_image_ids=set(), purpose="training",
        )
    with pytest.raises(ValueError, match="appears in"):
        validate_group_isolation({"train": ["a", "b"], "calibration": ["b"]})


def test_logistic_filter_is_bounded_and_checks_feature_dimension() -> None:
    model = LogisticCandidateFilter([1.0, -2.0], bias=0.1)
    probability = model.predict_person_probability([0.5, 0.25])
    assert 0.0 < probability < 1.0
    with pytest.raises(ValueError, match="dimension"):
        model.predict_person_probability([1.0])


def test_phase10c_wandb_gate_requires_online_tracking_only_for_model_runs() -> None:
    repository = Path(__file__).resolve().parents[1]
    config = json.loads(
        (repository / "configs/phase10c_forestbelongings_review_20261119.json").read_text()
    )
    wandb = config["wandb"]
    assert wandb["project"] == "logxy"
    assert wandb["required_for_actual_training_or_evaluation"] is True
    assert wandb["upload_media_or_artifacts"] is False
    assert wandb["run_created"] is False
