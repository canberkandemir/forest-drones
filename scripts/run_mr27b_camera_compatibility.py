"""MR-27B. Fixed calibration, non-TEST real observations and synthetic interventions."""

import argparse, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from forestpersons import mr27b_camera_compatibility as cam
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction, _match_predictions_at_iou
from forestpersons.experiment_tracking import ExperimentTracker, add_wandb_arguments, wandb_config_from_args
from forestpersons.mr27a_aos_dataset_audit import warp_rgb_to_thermal_frame
from forestpersons.mr28_multiview_multimodal_fusion import (
    run_canonical_mr25_exact,
    fuse_mv_thermal_with_rgb_branch,
)
from forestpersons.mr07_multimodal_fusion import fit_modality_score_calibrator, calibrate_predictions_map
from forestpersons.mr29_multiview_multimodal_simulation import (
    render_paired_rgb_thermal_views,
    project_paired_person_boxes,
)
from scripts.run_mr07_multimodal_fusion import _verify_all_checkpoints
from scripts.run_mr26b_reconciliation_and_sahi import _load_aos_40vp_context
from scripts.run_mr29_multiview_multimodal_simulation import (
    _instantiate_scene,
    build_simulation_design,
    _to_u8,
    _sar_summary,
    _calibrate_system_thresholds,
    _run_dino_unet_pseudo_cached,
    _run_mvr_rgb_on_images,
)
from scripts.run_mr30_aos_drone_swarm_simulation import _resume_views

T = "Thermal Dino U-Net single"
R = "RGB LoRA FCOS single"
B = "Thermal geometric consensus"
C = "Thermal-primary RGB geometric rescue"
D = "RGB localization then geometric consensus"
E = "Tiled thermal geometric consensus"
F = "Thermal-primary matched RGB integral rescue"
W = "Alignment-tolerant weighted boxes"
REAL = "Real O6 validation"
SIM = "Simulated 35 m"
TH = "dino_unet_pseudo_16c7"
RGB = "rgb_lora_full_mvr"
NAME = "mr27b_camera_compatibility"


def load(path):
    return json.loads(path.read_text())["predictions"]


def consensus(o, views, rgb=False):
    if len(views) == 1:
        return views[0]
    rows = {
        i: [EvaluationPrediction(o.key, d["box"], d["confidence"]) for d in v] for i, v in enumerate(views)
    }
    preds, _, _ = run_canonical_mr25_exact(
        rows,
        view_indices=list(rows),
        extrinsics_m3x4=o.poses,
        ref_index=0,
        K=o.K,
        distance_d=o.depth,
        tilt_x_deg=o.tx,
        tilt_y_deg=o.ty,
        image_id=o.key,
        source_conf_floor=0.12 if rgb else 0.50,
        single_view_rescue_conf=0.70 if rgb else 0.995,
    )
    return [dict(box=list(p.box), confidence=float(p.confidence)) for p in preds]


def systems(observations, cal=None):
    raw = {}
    for o in observations:
        refined = [
            fuse_mv_thermal_with_rgb_branch(
                [d for d in t if d["confidence"] >= 0.5],
                [d for d in r if d["confidence"] >= 0.15],
                "th_conf_unchanged_rgb_loc_refine",
                loc_w_th=0.60,
            )
            for t, r in zip(o.thermal, o.rgb, strict=True)
        ]
        row = {
            T: o.thermal[0],
            R: o.rgb[0],
            B: consensus(o, o.thermal),
            "rgb": consensus(o, o.rgb, True),
            D: consensus(o, refined),
        }
        if o.tiled is not None:
            row[E] = consensus(o, o.tiled)
        if o.integral is not None:
            row["integral"] = o.integral
        raw[o.key] = row
    maps = {k: {i: r[k] for i, r in raw.items()} for k in next(iter(raw.values()))}
    if cal is None:
        gt = {o.key: o.gt for o in observations}
        cal = {
            k: fit_modality_score_calibrator(maps[k], gt, list(gt), iou_threshold=0.25)
            for k in (B, "rgb", "integral")
            if k in maps
        }
    norm = {k: calibrate_predictions_map(maps[k], c) for k, c in cal.items() if k in maps}
    for label, branch, mode in [
        (C, "rgb", "F_th_primary_rgb_rescue"),
        (F, "integral", "F_th_primary_rgb_rescue"),
        (W, "rgb", "E_wbf_align_tol"),
    ]:
        if branch in norm:
            maps[label] = {
                i: fuse_mv_thermal_with_rgb_branch(
                    norm[B][i],
                    norm[branch][i],
                    mode,
                    w_th=0.80,
                    loc_w_th=0.55,
                    iou_match=0.15,
                    center_tol_px=18.0,
                )
                for i in raw
            }
    return {k: v for k, v in maps.items() if k not in ("rgb", "integral")}, cal


def calibration(train, test):
    if {o.key for o in train} & {o.key for o in test}:
        raise ValueError("Overlap")
    maps, cal = systems(train)
    th = _calibrate_system_thresholds(
        maps, [g for o in train for g in o.gt], [o.key for o in train], fp_budget=0.425
    )
    if any(v["cal_fp25"] > 0.425 for v in th.values()):
        raise ValueError("FP budget")
    return cal, th


def metrics(obs, maps, thresholds):
    ids = [o.key for o in obs]
    gt = [g for o in obs for g in o.gt]
    hits = {}
    result = []
    for label, mp in maps.items():
        t = thresholds[label]["threshold"]
        if set(mp) != set(ids):
            raise ValueError("Incomplete map")
        m = _sar_summary(gt, mp, ids, thr=t)
        m.pop("empty_fp", None)
        m["threshold"] = t
        hits[label] = set()
        for o in obs:
            pp = [
                EvaluationPrediction(o.key, d["box"], d["confidence"])
                for d in mp[o.key]
                if d["confidence"] >= t
            ]
            for _, g, _ in _match_predictions_at_iou(o.gt, pp, 0.25):
                if g is not None:
                    hits[label].add((o.key, g.annotation_id))
        result.append(dict(method=label, **m))
    for row in result:
        h = hits[row["method"]]
        ref = hits.get(B, hits.get(T, h))
        row.update(extra_hits_vs_thermal=len(h - ref), lost_hits_vs_thermal=len(ref - h))
    return result


def real_assets(root):
    views, frames, K = _load_aos_40vp_context(root)
    base = root / "data/aos/raw_lowres/RAW_lowresRGB"
    out = root / "outputs"
    src = json.loads(
        (out / "mr25_geometric_multiview_detection/pred_cache/dino_unet_pseudo_16c7.json").read_text()
    )["src"]
    c = out / "mr28_multiview_multimodal/cache"
    rgb = load(c / "rgb_564_rgb_lora_full_mvr.json")
    tiled = load(c / "dino_unet_pseudo_sahi2x2_564.json")
    integral = load(c / "rgb_int40_rgb_lora_full_mvr.json")
    train = []
    test = []
    images = {}
    planes = []
    errors = []
    for v in views:
        scene = v["scene"]
        cam.guard(v["split"], scene)
        ref = v["ref_idx"]
        key = v["vp_id"]
        idx = [ref] + [i for i in v["view_indices"] if i != ref]
        keys = [f"{scene}:{i:04d}" for i in idx]
        th = [[dict(box=d[:4], confidence=d[4]) for d in src[k]] for k in keys]
        o = cam.Observation(
            key,
            K,
            v["orig_Ms"][idx],
            v["d_opt"],
            v["tx_opt"],
            v["ty_opt"],
            th,
            [rgb[k] for k in keys],
            v["gts"],
            [tiled[k] for k in keys],
            integral[key],
            order=sorted(range(len(idx)), key=lambda i: abs(idx[i] - ref)),
        )
        if scene != "O6":
            train.append(o)
            continue
        p = base / scene / "poses"
        if not planes:
            cloud = cam.plane_from_cloud(p / "COLMAP/points3D.txt")
            rp = json.loads((p / "RGB_poses.json").read_text())["images"]
        plane = cam.camera_plane(o.poses[0], *cloud[:2])
        planes.append(
            dict(
                focus=o.depth,
                sparse_depth=plane[0],
                tilt_x=plane[1],
                tilt_y=plane[2],
                median_residual=cloud[2],
                sample_points=cloud[3],
            )
        )
        test.append(replace(o, plane=plane))
        mr = np.array(rp[ref]["M3x4"])
        errors.append(cam.check_projection(o, mr))
        im = np.asarray(Image.open(base / scene / "RGB_rect" / rp[ref]["imagefile"]).convert("RGB"))
        warped = warp_rgb_to_thermal_frame(im.astype(np.float32) / 255, mr, o.poses[0], K)[0]
        images[key] = (frames[keys[0]], _to_u8(warped))
    if (len(train), len(test)) != (35, 5) or max(errors) > 0.01:
        raise ValueError((len(train), len(test), errors))
    return train, test, images, planes, max(errors)


def sim_assets(root):
    cache = root / "outputs/mr29_multiview_multimodal_simulation/cache"
    t = load(cache / "th_dino_unet_pseudo_all_views.json")
    r = load(cache / "rgb_lora_mvr_all_views.json")
    ri = load(cache / "rgb_lora_mvr_integrals.json")
    train = []
    test = []
    images = {}
    scenes = {}
    cal, ev = build_simulation_design()
    if {x["seed"] for x in cal} & {x["seed"] for x in ev}:
        raise ValueError("Sim seed overlap")
    for split, specs in [("cal", cal), ("ev", ev)]:
        for i, spec in enumerate(specs):
            if split == "ev" and spec["regime"] not in ("occ_40", "occ_60"):
                continue
            key = f"{split}_{i:02d}_{spec['regime']}" + (f"_r{spec['rep']}" if split == "ev" else "")
            scene = _instantiate_scene(spec, key)
            sc = scene.base_scene
            keys = [f"{key}__v{j:02d}" for j in range(16)]
            o = cam.Observation(
                key,
                sc.K,
                np.stack(sc.Ms_used),
                sc.altitude_m,
                0,
                0,
                [t[k] for k in keys],
                [r[k] for k in keys],
                truth(scene, key),
                integral=ri[key],
                order=list(range(16)),
            )
            if split == "cal":
                train.append(o)
            else:
                test.append(o)
                if spec["regime"] == "occ_40":
                    scenes[key] = scene
                    rr = render_paired_rgb_thermal_views(scene)
                    images[key] = (_to_u8(rr["thermal_views"][0]), rr["rgb_views"][0])
    if (len(train), len(test)) != (12, 6):
        raise ValueError("Simulation design mismatch")
    return train, test, images, scenes


def truth(scene, key):
    return [
        EvaluationGroundTruth(key, b["target_id"], b["box_xyxy"])
        for b in project_paired_person_boxes(scene, view_idx=0)
    ]


def infer(cache, ckpts, items, tag):
    result = []
    for m, model, fn in [(0, TH, _run_dino_unet_pseudo_cached), (1, RGB, _run_mvr_rgb_on_images)]:
        frames = [(key, pair[m]) for key, pair in items.items() if pair[m] is not None]
        predictions = _resume_views(
            fn, Path(ckpts[model]["path"]), frames, torch.device("mps"), cache / f"{tag}_{m}.json"
        )[0]
        if set(predictions) != {k for k, _ in frames}:
            raise ValueError("Stale cache")
        result.append(predictions)
    return result


def relief(cache, ckpts, obs, scenes):
    frames = {}
    altered = []
    for o in obs:
        scene = scenes[o.key]
        z = scene.ground_z_grid
        y, x = np.mgrid[: z.shape[0], : z.shape[1]]
        terrain = z + 2 * np.sin(4 * np.pi * x / z.shape[1]) * np.cos(4 * np.pi * y / z.shape[0])
        modified = replace(scene, ground_z_grid=terrain.astype(np.float32), terrain_relief_m=2.0)
        rr = render_paired_rgb_thermal_views(modified)
        for i in range(16):
            frames[f"{o.key}_{i}"] = (_to_u8(rr["thermal_views"][i]), rr["rgb_views"][i])
        altered.append(replace(o, gt=truth(modified, o.key), integral=None))
    t, r = infer(cache, ckpts, frames, "terrain")
    return [
        replace(o, thermal=[t[f"{o.key}_{i}"] for i in range(16)], rgb=[r[f"{o.key}_{i}"] for i in range(16)])
        for o in altered
    ]


def lagged(root, lag):
    """Reuse synchronized MR-30 frames with RGB advanced by 0, 1 or 2 steps."""
    from forestpersons.mr29_multiview_multimodal_simulation import generate_paired_rgb_thermal_scene
    from forestpersons.mr30_aos_drone_swarm_simulation import project_person_boxes_at_timestamp

    c = root / "outputs/mr30_aos_drone_swarm_simulation/cache"
    t = load(c / "mr30_tracking_th_views.json")
    r = load(c / "mr30_tracking_rgb_views.json")
    result = []
    for e in range(2):
        ep = f"tr_ep{e}"
        scene = generate_paired_rgb_thermal_scene(
            scene_id=ep, seed=30261213 + 9000 + e * 73, target_occ_nominal=0.45, moving_speed_mps=1.2
        )
        people = [p.target_id for p in scene.targets_ext if p.is_person]
        scene = replace(
            scene,
            targets_ext=[
                replace(p, vx_mps=0.0, vy_mps=0.0) if p.target_id == people[2] else p
                for p in scene.targets_ext
            ],
        )
        for j in (0, 3, 7):
            key = f"{ep}__sync__t{j:02d}"
            gt = [
                EvaluationGroundTruth(key, b["target_id"], b["box_xyxy"])
                for b in project_person_boxes_at_timestamp(scene, timestamp_s=0.5 * j)
            ]
            result.append(
                cam.Observation(
                    key,
                    scene.base_scene.K,
                    np.stack(scene.base_scene.Ms_used),
                    35.0,
                    0,
                    0,
                    [t[f"{key}__v{i:02d}"] for i in range(16)],
                    [r[f"{ep}__sync__t{j+lag:02d}__v{i:02d}"] for i in range(16)],
                    gt,
                )
            )
    return result


def image_checks(cache, ckpts, domain, obs, images, th):
    obs = [o for o in obs if o.key in images]
    variants = [
        "native",
        "half",
        "stretch",
        "letterbox",
        "wide_proxy",
        "blur5",
        "blur15",
        "dark",
        "bright",
        "contrast",
        "mono",
    ]
    inputs = {}
    affines = {}
    for o in obs:
        for v in variants[1:]:
            k = o.key + "_" + v
            a, b = images[o.key]
            rr, aff = cam.representation(b, v)
            inputs[k] = (cam.representation(a, v)[0] if v != "mono" else None, rr)
            affines[k] = aff
    t, r = infer(cache, ckpts, inputs, "images_" + domain.split()[0])
    rows = []
    for v in variants:
        maps = {R: {}}
        if v != "mono":
            maps[T] = {}
        sizes = []
        areas = []
        for o in obs:
            k = o.key + "_" + v
            aff = affines.get(k, (1, 1, 0, 0))
            for method, src, base in [(R, r, o.rgb), (T, t, o.thermal)]:
                if method in maps:
                    maps[method][o.key] = base[0] if v == "native" else cam.invert(src[k], aff)
            for g in o.gt:
                w = (g.box[2] - g.box[0]) * aff[0]
                h = (g.box[3] - g.box[1]) * aff[1]
                sizes.append(min(w, h))
                areas.append(w * h)
        h, w = inputs[k][1].shape[:2] if v != "native" else (512, 512)
        for row in metrics(obs, maps, th):
            rows.append(
                dict(
                    domain=domain,
                    variant=v,
                    canvas=f"{w}x{h}",
                    median_short_edge_px=round(float(np.median(sizes)), 2),
                    median_box_area_px2=round(float(np.median(areas)), 2),
                    **row,
                )
            )
    return rows


def study(root, ckpts, cache):
    tables = {
        k: []
        for k in (
            "altitude_depth_robustness",
            "camera_pose_robustness",
            "cross_modal_alignment",
            "viewpoint_selection",
            "resolution_sensitivity",
            "motion_blur_exposure",
            "final_candidate_comparison",
            "fusion_robustness",
        )
    }
    info = {}
    for domain in (REAL, SIM):
        print("Loading", domain, flush=True)
        real = domain == REAL
        if real:
            train, test, images, planes, error = real_assets(root)
            info["sparse_plane"] = planes
            info["projection_max_error_px"] = error
        else:
            train, test, images, scenes = sim_assets(root)
        cal, th = calibration(train, test)
        info[domain] = dict(thresholds=th, train=len(train), evaluation=len(test))
        print("Locked", domain, th, flush=True)

        def record(dest, obs, parameter, value, unit, source=domain):
            maps, _ = systems(obs, cal)
            for m in metrics(obs, maps, th):
                tables[dest].append(dict(domain=source, parameter=parameter, value=value, unit=unit, **m))

        final = "final_candidate_comparison"
        depth = "altitude_depth_robustness"
        pose = "camera_pose_robustness"
        alignment = "cross_modal_alignment"
        record(final, test, "nominal", 0, "baseline")
        for dest in [depth, pose, alignment]:
            tables[dest].extend(r for r in tables[final] if r["domain"] == domain)
        u = "COLMAP units" if real else "m"
        cases = [
            (depth, "altitude_pct", [-10, -5, 5, 10], "% of focus depth"),
            (depth, "depth", [-0.5, -0.2, 0.2, 0.5] if real else [-4, -2, -1, 1, 2, 4], u),
            (depth, "plane_tilt", [-5, 5], "degrees x"),
            (pose, "translation", [0.02, 0.08, 0.2] if real else [0.1, 0.35, 1], u + " sigma xy"),
            (pose, "vertical", [0.08, 0.2] if real else [0.35, 1], u + " sigma z"),
            (pose, "rotation", [0.2, 0.5, 1, 2], "degrees sigma xy"),
            (pose, "focal_pct", [-5, -2, 2, 5], "% fx and fy"),
            (pose, "principal_x", [-16, -4, 4, 16], "px shared K"),
        ]
        for dest, kind, values, unit in cases:
            for v in values:
                record(dest, [cam.perturb(o, kind, v) for o in test], kind, v, unit)
        if real:
            record(depth, [cam.perturb(o, "sparse", 0) for o in test], "sparse", 0, "estimated plane")
        for v in (-16, -8, -4, 2, 4, 8, 16):
            record(
                alignment,
                [
                    replace(o, rgb=[cam.shift(a, v) for a in o.rgb], integral=cam.shift(o.integral, v))
                    for o in test
                ],
                "rgb_dx",
                v,
                "px",
            )
        for policy in ("adjacent", "baseline_diverse", "D_geom_coverage"):
            for k in [1, 2, 4, 8, 12, 16]:
                chosen = [cam.choose(o, k, policy) for o in test]
                record("viewpoint_selection", chosen, policy, k, "views")
                spans = []
                for o in chosen:
                    centers = np.stack([-m[:, :3].T @ m[:, 3] for m in o.poses])
                    spans.append(np.linalg.norm(centers - centers[0], axis=1).max())
                for row in tables["viewpoint_selection"]:
                    if row["domain"] == domain and row["parameter"] == policy and row["value"] == k:
                        row.update(mean_radius=round(float(np.mean(spans)), 4), radius_unit=u)
        print("Geometry complete", domain, flush=True)
        if not real:
            for step in (0, 1, 2):
                record(alignment, lagged(root, step), "rgb_lag", step * 500, "ms", "Simulated moving")
            flat = [replace(o, integral=None) for o in test if o.key in scenes]
            record(depth, flat, "terrain", 0, "m amplitude", "Simulated paired relief")
            record(
                depth,
                relief(cache, ckpts, flat, scenes),
                "terrain",
                2,
                "m amplitude",
                "Simulated paired relief",
            )
        for row in image_checks(cache, ckpts, domain, test, images, th):
            if row["variant"] in ("native", "half", "stretch", "letterbox", "wide_proxy"):
                tables["resolution_sensitivity"].append(row)
            if row["variant"] not in ("half", "stretch", "letterbox", "wide_proxy"):
                tables["motion_blur_exposure"].append(row)
    for dest in (depth, pose, alignment):
        for row in tables[dest]:
            if row["parameter"] == "nominal" or row["method"] not in (B, C, D, E, F, W):
                continue
            base = next(
                r
                for r in tables[dest]
                if r["domain"] == row["domain"]
                and r["method"] == row["method"]
                and (r["parameter"] == "nominal" or r["value"] == 0)
            )
            tables["fusion_robustness"].append(
                dict(
                    **row,
                    delta_AP50=round(row["AP50"] - base["AP50"], 4),
                    delta_FROC25=round(row["FROC25_0425"] - base["FROC25_0425"], 4),
                    within_budget=row["FP25"] <= 0.425,
                )
            )
    return tables, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    add_wandb_arguments(p)
    args = p.parse_args()
    root = args.data_root
    local = root / "outputs" / NAME
    cache = local / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    cfg = wandb_config_from_args(args)
    if cfg.mode != "online" or not torch.backends.mps.is_available():
        raise RuntimeError("Online W&B and MPS required")
    if (local / "results.json").exists():
        raise FileExistsError("Use the existing research results")
    ckpts = _verify_all_checkpoints(root)
    tracker = ExperimentTracker.start(
        cfg,
        config=dict(work_item="MR-27B", device="mps", budget=0.425, retraining=False),
        job_type="evaluation",
    )
    if not tracker.run_id or tracker._run.settings.mode != "online":
        raise RuntimeError("Online tracking required")
    tables, info = study(root, ckpts, cache)
    summary = dict(
        work_item="MR-27B",
        device="mps",
        budget=0.425,
        checkpoint_hashes={k: v["sha256"] for k, v in ckpts.items()},
        wandb=tracker.run_url,
        run_id=tracker.run_id,
        **info,
    )
    scalars = {"mr27b/projection_error_px": info["projection_max_error_px"]}
    for r in tables["final_candidate_comparison"]:
        if r["method"] in (B, C, D):
            for key in ("AP50", "R25", "FP25", "FROC25_0425"):
                scalars[f"mr27b/{r['domain'].split()[0]}_{[B,C,D].index(r['method'])}_{key}"] = r[key]
    tracker.log(scalars)
    tracker.update_summary(scalars)
    for k, rows in tables.items():
        cols = (
            ["domain", "method"]
            + (["variant"] if "variant" in rows[0] else ["parameter", "value", "unit"])
            + ["AP25", "AP50", "AP75", "R25", "FP25", "FROC25_0425", "FROC50_0425"]
        )
        tracker.log_table("mr27b_" + k, columns=cols, rows=[[r[c] for c in cols] for r in rows])
    tracker.finish()
    with (local / "results.json").open("x") as f:
        json.dump(dict(tables=tables, summary=summary), f, allow_nan=False, indent=2)
    print(summary["wandb"], {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
