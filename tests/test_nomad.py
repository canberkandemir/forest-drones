import pytest

from forestpersons.nomad import (
    activity_for_frame, assert_nomad_isolation, parse_nomad_annotation, parse_nomad_name,
    select_balanced_actor_rows,
)


def row(actor=3, distance=10, frame=1, visibility=20):
    name = f"Actor{actor:03d}_a{distance}_f{frame:04d}.jpg"
    return {"file_name": name, "image_id": name, "width": 5472, "height": 3078,
            "annotations": [{"bbox": [10, 20, 30, 40], "bbox_mode": 1,
                             "category_id": 0, "iscrowd": 0, "visibility": str(visibility)}]}


def test_nomad_name_and_xywh_conversion():
    assert parse_nomad_name("Actor003_a70_f0123.jpg") == {"actor": 3, "distance": 70, "frame": 123}
    parsed = parse_nomad_annotation(row())
    assert parsed["annotations"][0]["bbox_xyxy"] == [10.0, 20.0, 40.0, 60.0]
    assert parsed["visibility"] == 20


def test_nomad_rejects_invalid_visibility_and_box():
    bad = row(visibility=25)
    with pytest.raises(ValueError, match="visibility"): parse_nomad_annotation(bad)
    bad = row(); bad["annotations"][0]["bbox"][2] = 0
    with pytest.raises(ValueError, match="box"): parse_nomad_annotation(bad)


def test_balanced_selection_and_isolation():
    rows = []
    for actor in (1, 2):
        for distance in (10, 30, 50, 70, 90):
            for index, visibility in enumerate(range(10, 101, 10), 1):
                rows.append(row(actor, distance, distance * 10 + index, visibility))
    first = select_balanced_actor_rows(rows, actor_id=1, count=50, seed=7)
    second = select_balanced_actor_rows(rows, actor_id=2, count=50, seed=7)
    assert len(first) == 50
    assert {item["visibility"] for item in first} == set(range(10, 101, 10))
    assert_nomad_isolation(first, second)
    with pytest.raises(ValueError, match="overlap"): assert_nomad_isolation(first, first)


def test_activity_boundary_prefers_new_interval():
    labels = [{"id": 1, "labels": {"10": {
        "Walking": [["0001", "0100"]], "Hiding": [["0100", "0200"]],
    }}}]
    assert activity_for_frame(labels, actor_id=1, distance_m=10, frame_index=99) == "Walking"
    assert activity_for_frame(labels, actor_id=1, distance_m=10, frame_index=100) == "Hiding"
