from __future__ import annotations

from forestpersons.mvr_tiling import (
    Tile,
    axis_tiles,
    grid_tiles,
    map_tile_box,
    merge_detection_sets,
    suppress_duplicates,
)


def test_single_tile_and_non_square_grid_cover_every_edge() -> None:
    assert axis_tiles(913, 1, 0.2) == [(0, 913)]
    tiles = grid_tiles(1920, 1080, 3, 2, 0.2)
    assert len(tiles) == 6
    assert min(tile.x0 for tile in tiles) == 0
    assert min(tile.y0 for tile in tiles) == 0
    assert max(tile.x1 for tile in tiles) == 1920
    assert max(tile.y1 for tile in tiles) == 1080
    for y in (0, 200, 539, 900, 1079):
        for x in (0, 300, 959, 1500, 1919):
            assert any(tile.x0 <= x < tile.x1 and tile.y0 <= y < tile.y1 for tile in tiles)


def test_two_by_two_overlap_is_close_to_requested_fraction() -> None:
    tiles = grid_tiles(1920, 1080, 2, overlap_fraction=0.2)
    top = [tile for tile in tiles if tile.y0 == 0]
    horizontal_overlap = top[0].x1 - top[1].x0
    assert abs(horizontal_overlap / top[0].width - 0.2) < 0.01


def test_tile_box_mapping_translation_and_boundary_clipping() -> None:
    tile = Tile(800, 400, 1400, 1000)
    assert map_tile_box([10, 20, 620, 700], tile, 1280, 720) == [810.0, 420.0, 1280.0, 720.0]
    assert map_tile_box([-1000, -1000, -900, -900], tile, 1280, 720) is None


def test_overlapping_tile_duplicates_keep_higher_score() -> None:
    detections = [
        {"box": [100.0, 100.0, 200.0, 200.0], "confidence": 0.7},
        {"box": [102.0, 101.0, 201.0, 199.0], "confidence": 0.9},
        {"box": [400.0, 400.0, 450.0, 460.0], "confidence": 0.6},
    ]
    kept, removed = suppress_duplicates(detections, nms_iou=0.5)
    assert removed == 1
    assert [item["confidence"] for item in kept] == [0.9, 0.6]


def test_full_and_tile_merge_uses_same_duplicate_rule() -> None:
    full = [{"box": [20.0, 30.0, 60.0, 80.0], "confidence": 0.8}]
    tiled = [
        {"box": [21.0, 29.0, 61.0, 80.0], "confidence": 0.7},
        {"box": [200.0, 220.0, 240.0, 260.0], "confidence": 0.6},
    ]
    merged, removed = merge_detection_sets(full, tiled, nms_iou=0.5)
    assert removed == 1
    assert len(merged) == 2
