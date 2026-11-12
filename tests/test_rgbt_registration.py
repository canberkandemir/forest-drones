import numpy as np
from scipy import ndimage

from forestpersons.rgbt_registration import RegistrationResult, box_iou_xywh, phase_translation, transform_points, transform_points_local, transform_xywh, translation_matrix, warp_global


def synthetic_image() -> np.ndarray:
    image = np.zeros((96, 128), dtype=np.float32)
    image[15:35, 20:45] = 0.8
    image[50:75, 70:105] = 1.0
    image[30:45, 90:100] = 0.5
    return ndimage.gaussian_filter(image, 1.2)


def test_phase_translation_recovers_known_shift() -> None:
    fixed = synthetic_image()
    moving = ndimage.shift(fixed, shift=(3, 5), order=1, mode="constant")
    result = phase_translation(moving, fixed, max_shift=12)
    assert result.success
    assert abs(result.matrix[0, 2] + 5) <= 1
    assert abs(result.matrix[1, 2] + 3) <= 1


def test_global_warp_and_box_mapping_share_coordinate_convention() -> None:
    image = synthetic_image()
    matrix = translation_matrix(7, -4)
    warped, valid = warp_global(image, matrix, image.shape)
    assert valid.shape == image.shape
    source_peak = np.unravel_index(np.argmax(image), image.shape)
    assert np.unravel_index(np.argmax(warped), warped.shape) == (source_peak[0] - 4, source_peak[1] + 7)
    assert transform_xywh([10, 20, 4, 6], matrix) == [17.0, 16.0, 4.0, 6.0]


def test_homogeneous_point_transform_and_iou() -> None:
    points = transform_points(np.array([[2.0, 3.0], [5.0, 7.0]]), translation_matrix(-2, 4))
    assert np.allclose(points, [[0.0, 7.0], [3.0, 11.0]])
    assert box_iou_xywh([0, 0, 10, 10], [5, 0, 10, 10]) == 1 / 3


def test_local_transform_uses_nearby_correspondence() -> None:
    result = RegistrationResult("local_patch", True, np.eye(3), source_points=np.array([[10.0, 10.0], [100.0, 10.0]]), target_points=np.array([[12.0, 11.0], [94.0, 13.0]]))
    mapped = transform_points_local(np.array([[11.0, 10.0], [99.0, 10.0]]), result)
    assert np.allclose(mapped, [[13.0, 11.0], [93.0, 13.0]])
