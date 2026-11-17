import hashlib

import pytest

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.thermal_generalization import (
    evaluate_per_sequence,
    macro_operating_summary,
    protocol_metadata,
    sequence_eligibility,
    sequence_id,
    verify_immutable_file,
)


def test_sequence_eligibility_exposes_no_false_independent_sequence() -> None:
    audit = sequence_eligibility(
        available=("045", "052", "055", "056"),
        training=("045",), calibration=("056",), validation=("052",),
        previously_evaluated=("055",),
    )
    assert audit["genuinely_untouched"] == []
    assert audit["overlap_between_roles"] == []


def test_checkpoint_immutability_guard(tmp_path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"fixed")
    expected = hashlib.sha256(b"fixed").hexdigest()
    verify_immutable_file(checkpoint, expected)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_immutable_file(checkpoint, expected)


def test_protocol_metadata_is_identical_for_summary_and_wandb() -> None:
    digest = "a" * 64
    metadata = protocol_metadata("phase6-v1", digest)
    assert metadata == {"protocol_id": "phase6-v1", "protocol_sha256": digest}
    with pytest.raises(ValueError, match="provided together"):
        protocol_metadata("phase6-v1", None)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        protocol_metadata("phase6-v1", "A" * 64)


def test_per_sequence_metrics_preserve_fixed_threshold_and_counts() -> None:
    images = [
        {"id": 1, "file_name": "055_FPV/example1.jpg"},
        {"id": 2, "file_name": "055_FPV/example2.jpg"},
        {"id": 3, "file_name": "076_FPV/example3.jpg"},
    ]
    ground_truth = {
        image_id: [EvaluationGroundTruth(image_id, image_id, [0, 0, 10, 10], 20)]
        for image_id in (1, 2, 3)
    }
    predictions = {
        1: [EvaluationPrediction(1, [0, 0, 10, 10], 0.9)],
        2: [EvaluationPrediction(2, [0, 0, 10, 10], 0.5)],
        3: [
            EvaluationPrediction(3, [0, 0, 10, 10], 0.8),
            EvaluationPrediction(3, [20, 20, 30, 30], 0.7),
        ],
    }
    result = evaluate_per_sequence(images, ground_truth, predictions, threshold=0.6)
    assert sequence_id(images[0]["file_name"]) == "055"
    assert result["055"]["operating_point"]["confidence_threshold"] == 0.6
    assert result["055"]["operating_point"]["overall"]["true_positives"] == 1
    assert result["055"]["operating_point"]["overall"]["false_negatives"] == 1
    assert result["076"]["operating_point"]["overall"]["false_positives"] == 1
    assert 0.0 <= result["055"]["AP"] <= 1.0
    macro = macro_operating_summary(result)
    assert macro["sequence_count"] == 2.0
    assert macro["mean_recall"] == pytest.approx(0.75)
    assert macro["mean_fp_per_image"] == pytest.approx(0.5)
