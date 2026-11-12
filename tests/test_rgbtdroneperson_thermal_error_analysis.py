import numpy as np

from scripts.analyze_rgbtdroneperson_thermal_full_errors import iou_matrix, oracle_pairs


def test_oracle_matching_is_one_to_one() -> None:
    matrix = np.array([[0.9, 0.1], [0.8, 0.7]], dtype=np.float32)
    pairs = oracle_pairs(matrix, 0.5)
    assert len(pairs) == 2
    assert {(row, column) for row, column, _ in pairs} == {(0, 0), (1, 1)}


def test_iou_matrix_uses_xyxy_coordinates() -> None:
    matrix = iou_matrix([[0, 0, 10, 10]], np.array([[5, 0, 15, 10], [20, 20, 30, 30]], dtype=np.float32))
    assert np.isclose(matrix[0, 0], 1 / 3)
    assert matrix[0, 1] == 0
