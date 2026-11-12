"""Deterministic group-preserving splits for modality-specific RGBT pilots."""

from __future__ import annotations

import random
from collections.abc import Iterable


def grouped_train_calibration_evaluation_split(
    groups: Iterable[list[str]], *, train_count: int, calibration_count: int, seed: int
) -> dict[str, list[str]]:
    """Allocate complete near-duplicate groups without crossing roles.

    Singleton groups are abundant in RGBTDronePerson, allowing exact train and
    calibration counts while every remaining group becomes evaluation data.
    """

    values = [sorted(group) for group in groups]
    if any(not group for group in values):
        raise ValueError("groups must be non-empty")
    flattened = [item for group in values for item in group]
    if len(flattened) != len(set(flattened)):
        raise ValueError("items may belong to only one group")
    rng = random.Random(seed)
    rng.shuffle(values)
    result = {"train": [], "calibration": [], "evaluation": []}
    deferred = []
    for group in values:
        if len(result["train"]) + len(group) <= train_count:
            result["train"].extend(group)
        elif len(result["calibration"]) + len(group) <= calibration_count:
            result["calibration"].extend(group)
        else:
            deferred.append(group)
    # Fill exact targets with singleton groups moved from evaluation if needed.
    for role, target in (("train", train_count), ("calibration", calibration_count)):
        needed = target - len(result[role])
        if needed:
            singleton_indices = [i for i, group in enumerate(deferred) if len(group) == 1][:needed]
            if len(singleton_indices) != needed:
                raise ValueError(f"Cannot satisfy exact {role} count without splitting a group")
            for index in reversed(singleton_indices):
                result[role].extend(deferred.pop(index))
    result["evaluation"] = [item for group in deferred for item in group]
    if len(result["train"]) != train_count or len(result["calibration"]) != calibration_count:
        raise AssertionError("grouped split failed requested counts")
    return {role: sorted(items) for role, items in result.items()}
