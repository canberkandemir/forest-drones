import numpy as np

from forestpersons.mvr_tiling import grid_tiles
from forestpersons.tiny_object_tiling import (
    effective_tile_scale,
    map_candidate_arrays,
    object_size_bin,
    select_scored_candidates,
)


def test_rgbt_two_by_two_tiles_add_real_input_scale() -> None:
    tiles = grid_tiles(640, 512, 2, overlap_fraction=0.20)
    scales = [effective_tile_scale(tile, 672) for tile in tiles]
    assert len(tiles) == 4
    assert min(scales) > 2.3
    assert 9.0 * min(scales) / 16.0 > 1.3


def test_candidate_selection_uses_canonical_score_and_stable_topk() -> None:
    raw = {
        "boxes": np.array([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]], np.float32),
        "class_scores": np.array([0.81, 0.25, 0.64], np.float32),
        "centerness_scores": np.array([0.25, 1.0, 0.64], np.float32),
    }
    boxes, scores = select_scored_candidates(raw, score_floor=0.49, topk=2)
    assert boxes.tolist() == [[2.0, 2.0, 3.0, 3.0], [1.0, 1.0, 2.0, 2.0]]
    assert np.allclose(scores, [0.64, 0.5])


def test_candidate_mapping_and_fixed_size_bins() -> None:
    tile = grid_tiles(640, 512, 2, overlap_fraction=0.20)[-1]
    mapped = map_candidate_arrays(
        np.array([[0, 0, 20, 30]], np.float32),
        np.array([0.7], np.float32), tile, 640, 512,
    )
    assert mapped[0]["box"][:2] == [tile.x0, tile.y0]
    assert object_size_bin([0, 0, 9, 14]) == "tiny_lt16"
    assert object_size_bin([0, 0, 15, 20]) == "small_16_32"
    assert object_size_bin([0, 0, 40, 20]) == "larger_gt32"
