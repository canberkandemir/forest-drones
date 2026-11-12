"""Focused checks for the prepared T=1/2/4 hybrid ANN2SNN benchmark."""

from __future__ import annotations

import pytest
import torch

from forestpersons.dinov3_ann2snn import (
    MVR_SPIKE_SITES,
    SpikeSiteStats,
    SpikingMVRReadout,
    aggregate_spike_activity,
)
from forestpersons.dinov3_detector import DINOv3MVRFCOSHead, DINOv3MVRReadout
from scripts.evaluate_dinov3_mvr_ann2snn_v2 import load_reference_head


@pytest.mark.parametrize("timesteps", (1, 2, 4))
def test_fixed_timestep_conversion_shape_finite_and_deterministic(timesteps: int) -> None:
    torch.manual_seed(20261026)
    readout = DINOv3MVRReadout().eval()
    thresholds = {name: 1.0 for name in MVR_SPIKE_SITES}
    converted = SpikingMVRReadout(readout, thresholds, timesteps=timesteps).eval()
    features = torch.randn(4, 5, 7, 384)

    first, first_activity = converted(features)
    second, second_activity = converted(features)

    assert first.shape == (5, 7, 384)
    assert torch.isfinite(first).all()
    assert torch.equal(first, second)
    assert set(first_activity) == set(MVR_SPIKE_SITES) | {"overall"}
    assert set(second_activity) == set(first_activity)
    for name in first_activity:
        assert first_activity[name].activity == pytest.approx(second_activity[name].activity)
    aggregated = aggregate_spike_activity([first_activity])
    assert set(aggregated) == set(MVR_SPIKE_SITES) | {"overall"}
    assert first_activity["overall"].activity == pytest.approx(aggregated["overall"])
    assert 0.0 <= aggregated["overall"] <= 1.0


def test_converted_readout_does_not_carry_state_between_images() -> None:
    torch.manual_seed(7)
    readout = DINOv3MVRReadout().eval()
    thresholds = {name: 0.75 for name in MVR_SPIKE_SITES}
    converted = SpikingMVRReadout(readout, thresholds, timesteps=4).eval()
    image_a = torch.randn(4, 4, 6, 384)
    image_b = torch.randn(4, 4, 6, 384)

    output_a_before, _ = converted(image_a)
    converted(image_b)
    output_a_after, _ = converted(image_a)

    assert torch.equal(output_a_before, output_a_after)


def test_timestep_one_is_quantized_conversion_not_ann_passthrough() -> None:
    torch.manual_seed(11)
    readout = DINOv3MVRReadout().eval()
    # The production readout constructor deliberately zero-initializes this
    # residual projection, which makes ANN and converted outputs identical
    # before training regardless of the converted activations. Give the test
    # a deterministic nonzero trained-like residual so it exercises T=1.
    torch.nn.init.normal_(readout.residual.weight, mean=0.0, std=0.01)
    thresholds = {name: 1.0 for name in MVR_SPIKE_SITES}
    converted = SpikingMVRReadout(readout, thresholds, timesteps=1).eval()
    features = torch.randn(4, 3, 5, 384)

    with torch.no_grad():
        ann = readout(features)
        snn, activity = converted(features)

    assert ann.shape == snn.shape
    assert torch.isfinite(snn).all()
    assert activity["overall"].activity >= 0.0
    assert not torch.equal(ann, snn)


def test_overall_activity_weights_different_neuron_time_counts() -> None:
    opportunities = (1, 9, 4, 16, 2, 8)
    spikes = (1, 0, 2, 4, 1, 8)
    site_stats = {
        name: SpikeSiteStats(torch.tensor(float(spike_count)), neuron_steps)
        for name, spike_count, neuron_steps in zip(
            MVR_SPIKE_SITES, spikes, opportunities
        )
    }

    aggregate = aggregate_spike_activity([site_stats])
    expected = sum(spikes) / sum(opportunities)

    assert len(set(opportunities)) > 1
    assert aggregate["overall"] == pytest.approx(expected)
    assert aggregate["overall"] != pytest.approx(
        sum(site_stats[name].activity for name in MVR_SPIKE_SITES)
        / len(MVR_SPIKE_SITES)
    )


def test_reference_checkpoint_strict_load_and_arm_validation(tmp_path) -> None:
    model = DINOv3MVRFCOSHead()
    valid = tmp_path / "valid.pt"
    torch.save({"arm": "mvr", "model_state": model.state_dict()}, valid)
    loaded, metadata = load_reference_head(valid, torch.device("cpu"))
    assert metadata["arm"] == "mvr"
    assert set(loaded.state_dict()) == set(model.state_dict())

    invalid = tmp_path / "invalid.pt"
    torch.save({"arm": "baseline", "model_state": model.state_dict()}, invalid)
    with pytest.raises(ValueError, match="Full-MVR"):
        load_reference_head(invalid, torch.device("cpu"))
