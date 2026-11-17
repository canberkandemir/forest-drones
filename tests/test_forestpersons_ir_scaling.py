from forestpersons.forestpersons_ir_scaling import nested_thermal_rows, optimizer_budget_plan
from scripts.summarize_forestpersons_ir_scaling import parse_run, rank_correlation, sequence_from_name


def _row(image_id: int, sequence: str, camera=None):
    return {"id": image_id, "file_name": f"{sequence}/{sequence}-{image_id:05d}.jpg", "camera": camera}


def test_nested_scaling_is_deterministic_and_preserves_base() -> None:
    base = [_row(1, "060_scene"), _row(2, "060_scene")]
    extra = [_row(index, f"{index % 3 + 1:03d}_scene") for index in range(3, 15)]
    calibration = [_row(20, "056_FPV_Person_summer_forest")]
    rows = base + extra + calibration
    available = {f"images/{row['file_name']}" for row in rows}
    manifest = [{"image_id": row["id"], "file_name": row["file_name"]} for row in base]
    first = nested_thermal_rows(rows, available, manifest, sizes=(2, 6, 10), seed=7)
    second = nested_thermal_rows(rows, available, manifest, sizes=(2, 6, 10), seed=7)
    assert [row["id"] for row in first[10]] == [row["id"] for row in second[10]]
    assert [row["id"] for row in first[2]] == [1, 2]
    assert {row["id"] for row in first[6]} < {row["id"] for row in first[10]}
    assert 20 not in {row["id"] for row in first[10]}


def test_scaling_excludes_rgb_and_locked_sequences() -> None:
    base = [_row(1, "060_scene")]
    rows = base + [_row(2, "055_locked"), _row(3, "061_scene", camera="RGB"), _row(4, "062_scene")]
    available = {f"images/{row['file_name']}" for row in rows}
    result = nested_thermal_rows(
        rows, available, [{"image_id": 1, "file_name": base[0]["file_name"]}],
        sizes=(1, 2), seed=3,
    )
    assert [row["id"] for row in result[2]] == [1, 4]


def test_optimizer_budget_is_equal_across_dataset_sizes() -> None:
    plans = [optimizer_budget_plan(size, 750, 4) for size in (400, 1000, 3000)]
    assert {plan["optimizer_steps"] for plan in plans} == {750}
    assert {plan["image_exposures"] for plan in plans} == {3000}
    assert [plan["max_epochs"] for plan in plans] == [8, 3, 1]
    assert plans[0]["partial_epoch_images"] == 200


def test_scaling_summary_helpers_are_deterministic(tmp_path) -> None:
    label, path = parse_run(f"train400_frozen={tmp_path}")
    assert label == "train400_frozen"
    assert path == tmp_path
    assert sequence_from_name("052_FPV_Person_summer_forest/example.jpg") == "052"
    assert rank_correlation([(0.1, 0.2), (0.2, 0.4), (0.3, 0.8)]) == 1.0
