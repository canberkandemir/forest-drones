"""Small analytic camera fixtures. No datasets, tracking or model calls."""

import numpy as np
import pytest
from forestpersons import mr27b_camera_compatibility as cam
from forestpersons.mr25_multiview_fusion import compute_sfp_homography_ref_to_src


def sample():
    poses = np.repeat(np.eye(3, 4)[None, :, :], 16, axis=0)
    poses[:, 0, 3] = -np.arange(16) / 4
    return cam.Observation(
        "fixture",
        np.array([[500.0, 0, 256], [0, 500, 256], [0, 0, 1.0]]),
        poses,
        25.0,
        0,
        0,
        list(range(16)),
        list(range(16)),
        [],
        order=list(range(16)),
    )


def test_splits():
    cam.guard("VALID", "O6")
    for s, k in [("TEST", "F0"), ("TRAIN", "F7"), ("VALID", "O1"), ("TRAIN", "O6")]:
        with pytest.raises(ValueError):
            cam.guard(s, k)


def test_direction_scale_and_roundtrip():
    o = sample()
    H = compute_sfp_homography_ref_to_src(o.poses[0], o.poses[4], o.K, distance_d=o.depth)
    assert np.allclose(H @ np.array([256, 256, 1]), [236, 256, 1])
    o.tx, o.ty = 5, -2
    assert cam.check_projection(o) < 1e-8


def test_local_noise_and_intrinsics_are_isolated():
    o = sample()
    for kind in ["rotation", "translation", "vertical"]:
        alt = cam.perturb(o, kind, 0.2)
        assert np.array_equal(o.poses[0], alt.poses[0])
        assert not np.array_equal(o.poses[1:], alt.poses[1:])
    assert cam.perturb(o, "focal_pct", 5).K[0, 0] == 525
    assert cam.perturb(o, "principal_x", 4).K[0, 2] == 260
    assert o.K[0, 2] == 256 and o.K[0, 0] == 500
    with pytest.raises(ValueError):
        cam.perturb(o, "depth", -25)


@pytest.mark.parametrize("variant", ["native", "letterbox", "stretch", "wide_proxy", "half"])
def test_transform_restore(variant):
    frame = np.zeros((512, 512, 3), dtype=np.uint8)
    _, aff = cam.representation(frame, variant)
    a, b, l, t = aff
    src = np.array([19.0, 42.0, 136.0, 228.0])
    det = dict(box=src * [a, b, a, b] + [l, t, l, t], confidence=0.8)
    assert np.allclose(cam.invert([det], aff)[0]["box"], src)
    if variant == "letterbox":
        assert not cam.invert([dict(box=[0, 0, 5, 5])], aff)


def test_anchor_and_no_integral_leakage():
    o = sample()
    o.integral = [{}]
    for policy in ["baseline_diverse", "D_geom_coverage", "adjacent"]:
        for k in [1, 2, 4, 8, 12, 16]:
            group = cam.choose(o, k, policy)
            assert group.thermal[0] == 0 and len(set(group.thermal)) == k
            assert group.integral is None and group.rgb == group.thermal
    assert cam.choose(o, 2, "baseline_diverse").thermal == [0, 15]


def test_sparse_plane(tmp_path):
    p = tmp_path / "points.txt"
    p.write_text("".join(f"{i} {i%13} {i//13} {8+.1*(i%13)} 0 0 0\n" for i in range(260)))
    n, c, res, count = cam.plane_from_cloud(p)
    d, tx, ty = cam.camera_plane(sample().poses[4], n, c)
    assert d == pytest.approx(8.1) and abs(tx) < 1e-8 and ty < 0 and res < 1e-8 and count > 25


def test_rgb_not_assumed_thermal():
    im = np.full((64, 64, 3), 128, dtype=np.uint8)
    im[:, :, 0] = 50
    mono, _ = cam.representation(im, "mono")
    assert mono.shape == im.shape and np.array_equal(mono[:, :, 0], mono[:, :, 1])
    with pytest.raises(ValueError):
        cam.representation(im[:, :, 0], "mono")
