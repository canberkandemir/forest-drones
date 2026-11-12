from forestpersons.rgbt_split import grouped_train_calibration_evaluation_split


def test_grouped_split_is_exact_reproducible_and_leak_free() -> None:
    groups = [[f"single_{i}"] for i in range(20)] + [["near_a", "near_b"], ["near_c", "near_d"]]
    first = grouped_train_calibration_evaluation_split(
        groups, train_count=10, calibration_count=5, seed=17
    )
    second = grouped_train_calibration_evaluation_split(
        groups, train_count=10, calibration_count=5, seed=17
    )
    assert first == second
    assert len(first["train"]) == 10 and len(first["calibration"]) == 5
    roles = {item: role for role, items in first.items() for item in items}
    assert roles["near_a"] == roles["near_b"]
    assert roles["near_c"] == roles["near_d"]
    assert sum(len(items) for items in first.values()) == 24
