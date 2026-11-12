from types import SimpleNamespace

from forestpersons.box_scale_calibration import estimate_median_scale, scale_box_about_center


def test_scale_box_preserves_center_and_clips():
    box = scale_box_about_center([10, 10, 30, 20], 2.0, 2.0, 35, 25)
    assert box == [0.0, 5.0, 35.0, 25.0]


def test_estimate_median_scale_uses_matched_boxes():
    gt = {1: [SimpleNamespace(box=[0, 0, 20, 10])]}
    pred = {1: [SimpleNamespace(box=[5, 2.5, 15, 7.5])]}
    result = estimate_median_scale(gt, pred, minimum_iou=0.20)
    assert result["matched_boxes"] == 1
    assert result["width_scale"] == 1.25
    assert result["height_scale"] == 1.25
