#!/usr/bin/env python3
"""Create a metrics-only W&B smoke run without training or model artifacts."""

from __future__ import annotations

import argparse

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    add_wandb_arguments,
    wandb_config_from_args,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_wandb_arguments(parser)
    args = parser.parse_args()
    tracker = ExperimentTracker.start(
        wandb_config_from_args(args),
        config={
            "experiment": "wandb_metrics_smoke",
            "model": "synthetic_no_model",
            "dataset": "synthetic_no_data",
            "seed": 20261110,
            "uploads": "metrics_and_configuration_only",
        },
        job_type="smoke",
    )
    metrics = {
        "train": {"loss": 1.0},
        "evaluation": {
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "AR100": 0.0,
            "recall": 0.0,
            "R20": 0.0,
            "R40": 0.0,
            "FP_per_image": 0.0,
        },
    }
    tracker.log(metrics, step=0)
    tracker.update_summary(metrics)
    tracker.finish()
    print(f"W&B smoke run completed in {args.wandb_mode} mode for {args.wandb_project}")


if __name__ == "__main__":
    main()
