"""Camera-coordinate contracts and bounded perturbations for MR-27B."""

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
from .aos_pose_correction import perturb_extrinsics
from .mr27a_aos_dataset_audit import assert_mr27a_split_allowed, compute_cross_modal_rig_homography
from .mr25_multiview_fusion import compute_sfp_homography_ref_to_src, project_points_src_to_ref
from .mr28_multiview_multimodal_fusion import select_viewpoint_subset


def guard(split, scene):
    assert_mr27a_split_allowed(split, scene)
    if (split, scene) not in {("TRAIN", s) for s in ("O1", "O2", "O3", "O4", "O5", "F8", "F10")} | {
        ("VALID", "O6")
    }:
        raise ValueError("Only approved AOS non-TEST scenes")


@dataclass
class Observation:
    key: str
    K: np.ndarray
    poses: np.ndarray
    depth: float
    tx: float
    ty: float
    thermal: list
    rgb: list
    gt: list
    tiled: list | None = None
    integral: list | None = None
    plane: tuple | None = None
    order: list | None = None


def plane_from_cloud(path: Path):
    """Robust common plane in reconstruction coordinates without image labels."""
    with path.open() as f:
        points = np.array(
            [
                [float(v) for v in l.split(maxsplit=4)[1:4]]
                for i, l in enumerate(f)
                if i % 7 == 0 and not l.startswith("#") and l.strip()
            ]
        )
    design = np.c_[points[:, :2], np.ones(len(points))]
    keep = np.ones(len(points), bool)
    for _ in range(5):
        coef = np.linalg.lstsq(design[keep], points[keep, 2], rcond=None)[0]
        err = np.abs(points[:, 2] - design @ coef)
        keep = err <= max(1e-6, 3 * np.median(err))
    return np.array([-coef[0], -coef[1], 1.0]), float(coef[2]), float(np.median(err)), len(points)


def camera_plane(M, normal, offset):
    n = M[:, :3] @ normal
    d = (offset + n @ M[:, 3]) / n[2]
    n = n * np.sign(n[2])
    if not np.isfinite(d) or d <= 0:
        raise ValueError("Invalid forward plane")
    return (
        float(d),
        float(np.degrees(np.arctan2(-n[1], n[2]))),
        float(np.degrees(np.arctan2(n[0], np.hypot(n[1], n[2])))),
    )


def check_projection(obs, rgb_pose=None):
    pts = np.array([[45.0, 60.0], [256.0, 256.0], [412.0, 378.0]])

    def apply(H):
        q = np.c_[pts, np.ones(len(pts))] @ H.T
        return q[:, :2] / q[:, 2:]

    ref = obs.poses[0]
    kw = dict(distance_d=obs.depth, tilt_x_deg=obs.tx, tilt_y_deg=obs.ty)
    errors = []
    for src in obs.poses:
        uv = apply(compute_sfp_homography_ref_to_src(ref, src, obs.K, **kw))
        back, ok = project_points_src_to_ref(uv, src, ref, obs.K, **kw)
        if not ok.all():
            raise ValueError("Behind camera")
        errors.append(np.max(np.abs(back - pts)))
    if rgb_pose is not None:
        H, baseline, angle = compute_cross_modal_rig_homography(rgb_pose, ref, obs.K)
        rays = np.linalg.solve(obs.K, np.c_[pts, np.ones(len(pts))].T)
        rgb = obs.K @ rgb_pose[:, :3] @ ref[:, :3].T @ rays
        errors.append(np.max(np.abs(apply(H) - (rgb[:2] / rgb[2]).T)))
        if baseline > 1e-4 or abs(angle - 0.8896) > 0.01:
            raise ValueError("Unexpected rig poses")
    return float(max(errors))


def perturb(o, kind, value):
    K = o.K.copy()
    M = o.poses.copy()
    d, x, y = o.depth, o.tx, o.ty
    if kind == "sparse":
        d, x, y = o.plane
    elif kind == "depth":
        d += value
    elif kind == "altitude_pct":
        d *= 1 + value / 100
    elif kind == "plane_tilt":
        x += value
    elif kind == "focal_pct":
        K[0, 0] *= 1 + value / 100
        K[1, 1] *= 1 + value / 100
    elif kind == "principal_x":
        K[0, 2] += value
    elif kind in ("rotation", "translation", "vertical"):
        M, _ = perturb_extrinsics(
            M,
            anchor_index=0,
            seed=2702,
            **{
                dict(rotation="rot_sigma_xy_deg", translation="trans_sigma_xy", vertical="trans_sigma_z")[
                    kind
                ]: value
            }
        )
    else:
        raise ValueError(kind)
    if d <= 0:
        raise ValueError("Nonpositive depth")
    return replace(o, K=K, poses=M, depth=d, tx=x, ty=y)


def choose(o, k, policy):
    if not 1 <= k <= len(o.poses):
        raise ValueError("Invalid view count")
    if policy == "adjacent":
        idx = o.order[:k]
    else:
        idx, _ = select_viewpoint_subset(list(range(len(o.poses))), o.poses, 0, k, policy=policy)
    if idx[0] != 0:
        raise ValueError("Missing reference")
    return replace(
        o,
        poses=o.poses[idx],
        thermal=[o.thermal[i] for i in idx],
        rgb=[o.rgb[i] for i in idx],
        integral=None,
        tiled=None,
    )


def shift(dets, dx):
    return [dict(d, box=(np.asarray(d["box"]) + [dx, 0, dx, 0]).tolist()) for d in dets]


def representation(frame, variant):
    """Return image and source-to-canvas (scale x,y and offset x,y)."""
    h, w = frame.shape[:2]
    if variant in ("stretch", "letterbox", "half", "wide_proxy", "native"):
        W, H = dict(
            stretch=(512, 288), letterbox=(512, 288), half=(256, 256), wide_proxy=(1920, 1080), native=(w, h)
        )[variant]
        if variant == "letterbox":
            scale = min(W / w, H / h)
            a, b = round(w * scale), round(h * scale)
        else:
            a, b = W, H
        l, t = (W - a) // 2, (H - b) // 2
        out = np.zeros((H, W) + frame.shape[2:], dtype=np.uint8)
        out[t : t + b, l : l + a] = np.asarray(
            Image.fromarray(frame).resize((a, b), Image.Resampling.BILINEAR)
        )
        return out, (a / w, b / h, l, t)
    im = frame.astype(np.float32)
    if variant.startswith("blur"):
        im = uniform_filter1d(im, int(variant[4:]), axis=1)
    elif variant == "contrast":
        im = im.mean((0, 1)) + 0.5 * (im - im.mean((0, 1)))
    elif variant == "mono":
        if im.ndim != 3:
            raise ValueError("Expected visible color")
        im = np.repeat(np.asarray(Image.fromarray(frame).convert("L"))[:, :, None], 3, axis=2)
    elif variant in ("dark", "bright"):
        im *= 0.6 if variant == "dark" else 1.4
    else:
        raise ValueError(variant)
    return np.clip(np.rint(im), 0, 255).astype(np.uint8), (1.0, 1.0, 0, 0)


def invert(dets, affine, width=512, height=512):
    a, b, l, t = affine
    out = []
    for d in dets:
        box = np.clip((np.array(d["box"]) - [l, t, l, t]) / [a, b, a, b], 0, [width, height, width, height])
        if box[2] > box[0] and box[3] > box[1]:
            out.append(dict(d, box=box.tolist()))
    return out
