import pytest

from forestpersons.hard_negative_mining import (
    assert_partition_isolation, reviewed_training_negatives,
    summarize_automatic_candidates, training_gate,
)


def case(partition="training", eligible=True):
    return {"detection_id": "d1", "phase10d_partition": partition,
            "eligible_for_filter_training_or_calibration": eligible}


def test_only_reviewed_training_negatives_are_eligible():
    reviews = {"d1": {"label": "confirmed_belonging_false_positive"}}
    assert len(reviewed_training_negatives([case()], reviews)) == 1
    assert reviewed_training_negatives([case()], {}) == []
    with pytest.raises(ValueError, match="Protected"):
        reviewed_training_negatives([case(eligible=False)], reviews)


def test_person_ambiguous_and_crowd_are_excluded():
    for label in ("confirmed_person", "ambiguous", "ignore_crowd"):
        assert reviewed_training_negatives([case()], {"d1": {"label": label}}) == []


def test_partition_isolation_checks_samples_and_acquisitions():
    train = [{"sample_key": "train:1", "image_id": 1, "acquisition_group": "a"}]
    assert_partition_isolation(train, [{"sample_key": "validation:2", "image_id": 2, "acquisition_group": "b"}])
    with pytest.raises(ValueError, match="Acquisition"):
        assert_partition_isolation(train, [{"sample_key": "validation:2", "image_id": 2, "acquisition_group": "a"}])


def test_automatic_overlap_remains_uncertain_and_gate_stays_closed():
    rows = [
        {"image_id": "1", "outcome": "belonging_overlap_requires_review", "belonging_category": "bag", "score": "0.8"},
        {"image_id": "1", "outcome": "ambiguous_or_other", "belonging_category": "", "score": "0.7"},
        {"image_id": "2", "outcome": "person_tp", "belonging_category": "", "score": "0.9"},
    ]
    summary = summarize_automatic_candidates(rows)
    assert summary["candidate_images"] == 2
    assert summary["uncertain_negative_candidates"] == 2
    assert summary["automatic_candidates_are_verified_negatives"] is False
    assert training_gate(0)["training_authorized_by_evidence"] is False
