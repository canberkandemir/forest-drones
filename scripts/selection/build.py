"""Read-only evidence selection. No model imports, scoring, fitting or threshold searches."""

import ast, csv, hashlib, json, os
from pathlib import Path
from collections import Counter

B = Path("docs/benchmarks")
M = B / "mr13_consolidation_20261213"
HERE = Path(__file__).parent
LABELS = {
    "24": "mr24_sar_all_families",
    "28": "mr28_pipeline_comparison",
    "29": "mr29_sahi_high_altitude",
    "heat": "mr29_environmental_sensitivity",
    "30": "mr30_final_candidate_comparison",
    "tracks": "mr30_temporal_tracking_analysis",
    "short": "mr30_swarm_configuration_benchmark",
    "21": "aos_real_approaches_1_to_7",
    "22": "mr22_adaptive_viewpoint_selection",
}
BUDGET = 0.425
LOSO = "Real AOS 4024677, 6 positive LOSO folds, 30 positive references, 192 repeated GT, 10 empty references. Pooled ranked curves."
PROTOCOL = {
    "28": LOSO,
    "21": LOSO,
    "29": "Simulated high altitude or wide FoV, 9 scenes, 27 GT",
    "heat": "Simulated 310 K, 3 scenes, 9 GT",
    "30": "Simulated 1.2 m/s, 6 paired worlds, 18 moving GT",
    "tracks": "Simulated observed-only tracking, two 10-frame episodes at 2 Hz",
    "short": "Simulated straight 1.2 m/s, first four views in 0.45 s, 3 scenes",
    "22": "Simulated selection at 16 views, oracle clear rays evaluation only",
    "legacy": "ForestPersons independent1200, frozen rule B at IoU50",
}


def read(path, delimiter=","):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def table(key):
    return read(HERE / (key + ".psv"), "|")


def native(prefix):
    return next(B.rglob(prefix + "*.csv"))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(p, rows):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def runner(n):
    return next(Path("scripts").glob(f"run_mr{n}_*.py"))


def module(n):
    return next(Path("src/forestpersons").glob(f"mr{n}_*.py"))


def spec(n, name):
    for x in ast.parse(runner(n).read_text()).body:
        if isinstance(x, ast.AnnAssign) and x.target.id == name:
            return ast.literal_eval(x.value)
    raise ValueError(name)


def verify(d):
    legacy = json.loads(
        next(Path("experiments/fusion/configs").glob("yolo_dino_selective_frozen*")).read_text()
    )
    assert sha(d / legacy["source_experiment"]) == legacy["source_experiment_sha256"]
    models = spec("20b", "RGB_DETECTOR_SPECS") | spec("07", "THERMAL_SPECS")
    hashes = json.loads(next(B.rglob("mr27b_summary.json")).read_text())["checkpoint_hashes"]
    keys = dict(
        Y="rgb_yolo11s_train5000",
        F="rgb_frozen_full_mvr",
        L="rgb_lora_full_mvr",
        T="thermal_lora_full_mvr",
        C="thermal_frozen_full_mvr",
        U="thermal_yolo11s",
        P="dino_unet_pseudo_16c7",
        B="dino_unet_box_16c7",
    )
    models["selective_b_fcos"] = legacy["checkpoints"]["dinov3_lora_fcos"]
    hashes["selective_b_fcos"] = models["selective_b_fcos"]["sha256"]
    keys["S"] = "selective_b_fcos"
    for key, ident, h in [
        ("Q", "train3000_frozen", "78f64a49e3c10cec193465b0d8544f2a8767e6f2afe31f5c0ca7fb89eb8c09ed"),
        ("A", "train1000_lora", "d1e7c46dc4a242f561b20383c5dac0b8ba9f5ed1af20c985e38b61ea5ffb5993"),
    ]:
        folder = "outputs/forestpersons_ir/phase5_thermal_scaling_20261116/"
        assert h in (d / folder / f"evaluation_{ident}_cal100_val600/summary.json").read_text()
        keys[key] = ident
        hashes[ident] = h
        models[ident] = {"path": folder + ident + ("_r4" if key == "A" else "") + "_steps750/final.pt"}
    configs = {
        "Y": "5000 images, 640, batch 8, best epoch 47",
        "U": "1000 images, 20 epochs, last",
        "S": "5000 images, rank 4 q/v, FCOS init, two epochs",
        "L": "5000, rank 4 q/v, two epoch continuation",
        "F": "5000, frozen backbone, two epoch continuation",
        "P": "400, thermal pseudo masks, 10 epochs AdamW 0.0003",
        "B": "400, rectangle masks, 10 epochs AdamW 0.0003",
    }
    out = {}
    for code, k in keys.items():
        m = models[k]
        path = m.get("rel_ckpt") or m.get("rel_path") or m["path"]
        assert sha(d / path) == hashes[k], k
        rgb = code in "YFLS"
        yolo = code in "YU"
        decoder = code in "PB"
        entry = (
            (str(runner("20b")) + (":_run_yolo_rgb_on_images" if yolo else ":_run_mvr_rgb_on_images"))
            if rgb
            else str(runner("25")) + ":run_or_load_all_model_caches"
        )
        if code == "S":
            entry = "scripts/evaluate_forestpersons_framework.py:predict_dinov3_lora"
        if code in ("Q", "A"):
            entry = "scripts/evaluate_forestpersons_ir_zero_shot.py:main"
        assert Path(entry.split(":")[0].split(" ")[0]).is_file()
        out[code] = dict(
            key=code,
            inference_entry=entry,
            identifier=k,
            backbone="YOLO11s" if yolo else "DINOv3 ViT-S/16",
            head=(
                "YOLO detection"
                if yolo
                else "Dino U-Net" if decoder else "LoRA FCOS" if code == "S" else "Full-MVR FCOS"
            ),
            training_set="ForestPersons RGB" if rgb else "ForestPersonsIR",
            training=configs.get(
                code,
                ("3000" if code in "TQ" else "1000")
                + " images, 750 steps, "
                + ("rank 4 q/v" if code in "TA" else "frozen"),
            ),
            preprocessing=("RGB" if rgb else "thermal gray repeated")
            + (
                " 640 stride-padded"
                if yolo
                else (
                    " 320 x 256 bilinear, divide 255, FP32"
                    if decoder
                    else " bicubic short side 672, pad to 16, processor mean/std"
                )
            ),
            path=path,
            sha256=hashes[k],
            verified=True,
        )
    return out


def pareto(rows, benefits, cost):
    """Return nondominated IDs in one pre-matched group with complete observations."""
    assert len({r["protocol"] for r in rows}) == 1

    def dominates(x, y):
        a = [float(x[k]) for k in benefits] + [-float(x[cost])]
        b = [float(y[k]) for k in benefits] + [-float(y[cost])]
        return all(i >= j for i, j in zip(a, b)) and any(i > j for i, j in zip(a, b))

    return {r["id"] for r in rows if not any(dominates(o, r) for o in rows)}


def settings(tag, p, r):
    cfg = {}
    if tag == "24":
        cfg.update(threshold=r["locked_thr"], fit="historical source calibration, IoU50")
        if p["id"] in ["box", "pseudo"]:
            cfg.update(
                mask_threshold=0.8 if p["id"] == "box" else 0.3,
                min_area=64,
                score="mean" if p["id"] == "box" else "p90",
            )
    if tag == "legacy":
        cfg.update(
            threshold=0,
            config="experiments/fusion/configs/yolo_dino_selective_frozen_20261015.json",
            fit="frozen calibration200 monotonic bins",
            yolo_keep=0.1,
            yolo_rescue=0.01,
            dino_support=0.5,
            iou=0.3,
            area_consistency=0.25,
            nms=0.5,
        )
    if tag in ("28", "29", "30", "heat", "short", "tracks", "22"):
        cfg.update(probabilities="FP32", mask_threshold=0.30, min_area_input=64, score="p90")
        if p["id"] not in ["single", "mono_track"]:
            cfg.update(
                views=4 if tag == "short" else 16,
                geometry="center_scale",
                method="F_mv_consensus",
                assoc_iou=0.25,
                center_dist_px=18,
                baseline_length_scale=0.65,
                min_distinct_views=2,
                source_conf_floor=0.50,
                single_view_rescue_conf=0.995,
            )
    if tag == "28":
        folds = [x for x in read(native("mr28_scene_breakdown")) if x["pipeline_id"] == r["pipeline_id"]]
        cfg.update(
            held_scene_thresholds_rounded={x["scene"]: x["cal_thr"] for x in folds},
            fit="IoU25 atomic on remaining references, six folds. No universal threshold.",
            threshold=None,
        )
        if p["id"] != "single":
            cfg.update(aperture_radius=5.5, focus="B_glv_opt_integral", policy="baseline_diverse")
        if p["id"] in ["rescue", "weighted"]:
            cfg.update(
                score="p90 then separate fold Platt fits on thermal consensus and matched RGB integral",
                w_th=0.8,
                loc_w_th=0.55,
                iou_match=0.15,
                center_tol_px=18,
                rgb_rescue_floor=0.55,
                nms=0.5,
            )
        if p["id"] == "localize":
            cfg.update(
                rgb_floor=0.15, loc_w_th=0.60, iou_match=0.15, center_tol_px=18, confidence="preserve thermal"
            )
    if tag in ("29", "heat", "30", "tracks", "short"):
        sim = "29" if tag in ("29", "heat") else "30"
        thresholds = json.loads(next(B.rglob("mr" + sim + "_summary.json")).read_text())[
            "calibration_thresholds_at_0425" if sim == "29" else "calibration_thresholds"
        ]
        key = {
            "tiles": "F_mv_mm_max_recall",
            "kalman": "thermal_mv",
            "byte": "mv_mm_max_recall",
            "mono_track": "thermal_single",
        }.get(p["id"], p["operation"])
        cfg.update(
            fit="12 simulated calibration scenes, frozen IoU25 only",
            threshold=thresholds[key]["threshold"],
            stream=key,
        )
        if key == "mv_mm_max_loc":
            cfg.update(
                loc_w_th=0.55,
                iou_match=0.15,
                center_tol_px=18,
                confidence="preserve thermal",
                rgb_input="registered per-view boxes",
            )
        if key in ["mv_mm_max_recall", "mv_mm_wbf", "F_mv_mm_max_recall", "G_mv_mm_wbf_align_tol"]:
            cfg.update(
                score_calibration="separate simulation Platt fits at IoU25",
                rgb_input="matched integral for nominal 16 views, geometric RGB if unavailable",
            )
            cfg.update(w_th=0.78, loc_w_th=0.55, iou_match=0.15, center_tol_px=18, rgb_rescue_floor=0.55)
        if tag == "tracks":
            cfg.update(low_thr=0.25, min_hits=1, max_age=3)
        if tag == "29":
            cfg.update(
                thermal_tiles=str(runner("29")) + ":_run_dino_unet_pseudo_cached",
                rgb_tiles=str(runner("29")) + ":_run_mvr_rgb_sahi_2x2_cached",
                rgb_merge_iou=0.45,
                grid=[2, 2],
                overlap=0.20,
                merge="thermal Hann maps, RGB box WBF",
                min_area_input="max(16, round(64*W*H/(320*256)*0.35))",
            )
    if tag == "21":
        cfg.update(fit="LOSO, median only", median_threshold=r["median_sel_thr"])
    if tag == "22":
        row = next(
            x
            for x in read(native("mr22_detection_occlusion"))
            if x["model"] == "dino_unet_pseudo_mask" and x["approach"] == "C_exact_mr25"
        )
        cfg.update(threshold=row["cal_thr_0425"], fit="MR22 simulation calibration only")
    return cfg


def source_record(tag, r):
    def first(*keys):
        return next((r[k] for k in keys if r.get(k) not in (None, "", "nan")), "")

    out = {}
    for k in "R25 R50 R75 AP25 AP50 AP75 FROC25 FROC50 FP25 FP50".split():
        if tag == "30":
            out[k] = first("moving_" + k)
        elif k.startswith("FROC"):
            out[k] = first(k + "_0425", "pooled_" + k + "_0425", "mr25_" + k + "_0425")
        else:
            out[k] = first("LOSO_" + k, "loso_" + k, k + "_img", k, "mr25_" + k + "_at_cal", "pooled_" + k)
    out.update(
        COCO_AP=first("COCO_AP", "AP"),
        empty_FP=first("empty_FP_at_sel_thr", "empty_fp"),
        IDF1=first("obs_IDF1"),
        oracle_blind=first("oracle_blind_0"),
    )
    return out


def reproduce(tag, p, src, d):
    if tag == "legacy":
        tool = Path("scripts/evaluate_selective_fusion_holdout.py")
        s = json.loads((d / src).read_text())["settings"]
        cmd = (
            "python "
            + str(tool)
            + " "
            + " ".join(
                "--" + k.replace("_", "-") + ' "$LOGXY_ROOT/' + s[k] + '"'
                for k in (
                    "root",
                    "manifest",
                    "yolo_predictions",
                    "dino_predictions",
                    "frozen_config",
                    "source_summary",
                )
            )
            + ' --output-dir "$NEW_OUTPUT"'
        )
        return (
            tool,
            cmd,
            "src/forestpersons/selective_fusion.py:supported_yolo_rescue",
            "Prior calibrated summaries, fixed manifests and saved predictions",
        )
    stage = {"heat": "29", "tracks": "30", "short": "30"}.get(tag, tag)
    tool = runner(stage)
    args = (
        '--artifact-root "$LOGXY_ROOT" --output-dir "$NEW_OUTPUT"'
        if stage == "24"
        else '--data-root "$LOGXY_ROOT" --device mps'
    )
    cmd = f'PYTHONPATH=src:. python {tool} {args} --wandb-mode online --wandb-project logxy --wandb-entity "$WANDB_ENTITY" --wandb-group {tool.stem[4:]} --wandb-run-name "$NEW_RUN" --tracking-phase {tool.stem[4:]} --tracking-local-root "$LOGXY_EXPERIMENT_TRACKING_ROOT"'
    fn = {
        "21": "run_stage3a_aos_approaches_1_to_7",
        "22": "run_stage3_and_4_detectors_and_adaptive",
        "24": "main",
        "29": "_build_all_8_systems_for_scenes",
        "30": "_fuse_view_subset_for_unit",
        "28": {
            "rescue": "_build_pipeline2_mv_then_mm",
            "weighted": "_build_pipeline2_mv_then_mm",
            "localize": "_build_pipeline1_mm_then_mv",
            "single": "main",
        }.get(p["id"], "_build_mv_predictions"),
    }[stage]
    assert "def " + fn + "(" in tool.read_text()
    fusion = f"{tool}:{fn}"
    if tag == "tracks":
        fusion += " + src/forestpersons/mr20b_tracking.py:run_tracker_on_sequence"
    deps = {
        "24": "MR24 saved outputs, manifests, MR23 workbook and historical calibration summaries",
        "21": "AOS thermal and projection inputs, MR25 context and MR21 historical assets",
        "22": "MR22 synthetic geometry, sensor settings and simulator seed",
        "28": "MR18B focus table, non-TEST 4024677 poses, cameras, MR25 thermal cache, MR28 registered RGB and integral caches",
        "29": "MR22/29 simulator assets and original calibration caches",
        "30": "MR29 simulator calibration, MR30 schedule, tracking and stream caches",
    }[stage]
    return tool, cmd, fusion, deps


def generate(d, out, config, online_id):
    out.mkdir(parents=True, exist_ok=False)
    config.mkdir(parents=True, exist_ok=False)
    checkpoints = verify(d)
    norm = {r["result_id"]: r for r in read(M / "mr13_normalized_benchmark.csv")}
    sources = {r["path"]: r["sha256"] for r in read(M / "mr13_result_provenance.csv")}
    runs = {r["run_id"]: r for r in read(M / "mr13_wandb_reconciliation.csv")}
    assert len(norm) == 7133 and len(runs) == 365
    focus = "outputs/mr18b_aos_visibility_optimization/real_optimization_per_viewpoint.csv"
    assets = [
        focus,
        "outputs/mr25_geometric_multiview_detection/pred_cache/dino_unet_pseudo_16c7.json",
        *[
            "outputs/mr28_multiview_multimodal/cache/" + x + "_rgb_lora_full_mvr.json"
            for x in ("rgb_int40", "rgb_564")
        ],
    ]
    assert all((d / k).is_file() for k in assets)
    assert len([r for r in read(d / focus) if r["candidate_id"] == "B_glv_opt_integral"]) == 40
    baseline = native("mr28_unimodal_baselines")
    assert sha(baseline) == sources[str(baseline)]
    geo = {
        r["model"]: float(r["FROC25_0425"])
        for r in read(baseline)
        if r["representation"] == "D_multiview_thermal_MR25"
    }
    assert geo == {
        checkpoints[k]["identifier"]: v
        for k, v in zip("UCTPB", [0.40625, 0.19792, 0.08854, 0.99479, 0.17188])
    }
    decisions = []
    cal = []
    profiles = []
    repro = []
    records = {}
    for p in table("profiles"):
        ident = p["id"]
        tag = p["source"].split(":")[0]
        rowid = p["source"]
        if tag == "legacy":
            src = "outputs/fusion/yolo_dino_selective_independent1200_20261015/frozen_evaluation/summary.json"
            data = json.loads((d / src).read_text())
            assert sha(Path(data["settings"]["frozen_config"])) == data["settings"]["frozen_config_sha256"]
            result = data["results"]["selective_B"]
            op = result["locked"]
            r = dict(result["pycocotools"], R50=op["overall"]["recall"], FP50=op["false_positives_per_image"])
            report = next(Path("docs/reports").glob("forestpersons_yolo*independent*"))
            assert f"{r['R50']:.4f}" in report.read_text()
            digest = sha(d / src)
            commit = "cadeb44"
            run = "unlinked"
        else:
            n = int(rowid.split(":")[1])
            rowid = LABELS[tag] + "#" + str(n)
            meta = norm[rowid]
            src = meta["source"]
            digest = sha(Path(src))
            assert digest == sources[src]
            r = read(src)[n - 2]
            run = meta["wandb"]
            commit = meta["git_commit"]
            assert runs[run]["state"] == "finished"
            report = next(
                Path("docs/reports").glob(
                    "mr" + {"heat": "29", "tracks": "30", "short": "30"}.get(tag, tag) + "_*.md"
                )
            )
        protocol = PROTOCOL.get(tag) or (
            "ForestPersons holdout1200, calibration200, exposed image-disjoint"
            if "rgb" in ident
            else "ForestPersonsIR val600, calibration100"
        )
        values = source_record(tag, r)
        cost = "FP50" if tag in ("24", "legacy") else "FP25"
        fp = values[cost]
        decision = dict(
            id=ident,
            method=p["method"],
            use_case=p["use_case"],
            status=p["status"],
            protocol=protocol,
            **values,
            budget_metric=cost if fp != "" else "",
            margin=round(BUDGET - float(fp), 7) if fp != "" else "",
            alternative=p["alternative"],
            rationale=p["why"],
            limitation=p["limit"],
            result_id=rowid,
        )
        cfg = settings(tag, p, r)
        geometry = (
            "single frame"
            if tag in ("legacy", "24") or ident in ("single", "mono_track")
            else (
                "calibrated aperture and reference plane"
                if tag == "21"
                else str(cfg["views"]) + " views, intrinsics, poses and validated plane"
            )
        )
        modality = (
            "RGB"
            if tag == "legacy" or ident.startswith("rgb")
            else "paired RGB and thermal" if "L" in p["weights"] else "thermal"
        )
        decision.update(modality=modality, geometry=geometry)
        decisions.append(decision)
        records[rowid] = decision
        tool, cmd, func, deps = reproduce(tag, p, src, d)
        codes = [] if p["weights"] == "none" else p["weights"].split()
        output = (
            "observed identities and tracks"
            if tag == "tracks"
            else (
                "coverage and uncertainty"
                if tag == "22"
                else "anomaly alerts" if tag == "21" else "scored boxes and observation validity"
            )
        )
        profile = dict(
            id=ident,
            method=p["method"],
            status=p["status"],
            modality=modality,
            geometry=geometry,
            operation=p["operation"],
            checkpoint_keys=p["weights"],
            output=output,
            entry=func,
            config="configs/final_selection/" + ident + ".json",
        )
        profiles.append(profile)
        cal.append(
            dict(
                id=ident,
                method=p["method"],
                protocol=protocol,
                threshold=cfg.get("threshold"),
                calibration=cfg.get("fit"),
                settings=json.dumps(cfg, separators=(",", ":")),
                independent_validation_required=True,
            )
        )
        repro.append(
            dict(
                id=ident,
                inference=" + ".join(checkpoints[k]["inference_entry"] for k in codes) or func,
                method=p["method"],
                source=src,
                result=rowid,
                sha256=digest,
                report=str(report),
                run=run,
                commit=commit,
                entry=func,
                command=cmd,
                dependencies=deps,
                config=profile["config"],
            )
        )
        dump(
            config / (ident + ".json"),
            dict(
                **profile,
                checkpoints=[checkpoints[k] for k in codes],
                settings=cfg,
                operating_metric=decision["budget_metric"],
                fp_budget=BUDGET,
                field_validated=False,
                source=rowid,
                dependencies=assets if tag == "28" else deps,
            ),
        )
    # Explicit Pareto axes. Never compare reference and simulation or transfer differentials.
    groups = [
        ("RGB", "rgb rgb_frozen rgb_lora", "R50 AP50 AP75", "FP50"),
        ("IR 1000", "thermal_compact thermal_lora1000 thermal_yolo", "R50 AP50 AP75", "FP50"),
        ("IR 3000", "thermal thermal_quiet", "R50 AP50 AP75", "FP50"),
        ("AOS paired", "rescue weighted localize", "R25 R50 AP50 FROC25 FROC50", "FP25"),
        ("Moving synchronized", "sync_weighted sync_rescue sync_localize", "R25 R50 AP50 FROC25", "FP25"),
    ]
    for title, ids, axes, cost in groups:
        group = [x for x in decisions if x["id"] in ids.split()]
        assert len(group) == len(ids.split())
        front = pareto(group, axes.split(), cost)
        for x in group:
            x.update(
                comparison=title,
                pareto="frontier" if x["id"] in front else "dominated",
                axes=axes + " vs " + cost,
            )
    audit = []
    for a in read(M / "mr13_final_candidate_matrix.csv"):
        b = records[a["result_id"]]
        for k, key in [
            ("recall25", "R25"),
            ("recall50", "R50"),
            ("AP50", "AP50"),
            ("AP75", "AP75"),
            ("FP25", "FP25"),
            ("FP50", "FP50"),
            ("FROC25_0425", "FROC25"),
            ("FROC50_0425", "FROC50"),
            ("IDF1", "IDF1"),
            ("blind_fraction", "oracle_blind"),
        ]:
            if a[k] != "":
                assert abs(float(a[k]) - float(b[key])) < 1e-8, (k, a, b)
        audit.append(
            dict(original_family=a["family"], candidate=a["method"], evidence_quality=a["quality"], **b)
        )
    assert len(audit) == 18
    routes = table("routes")
    for row in routes:
        ref = next((x for x in decisions if x["id"] == row["profile"]), None)
        row.update(
            evidence=ref["result_id"] if ref else "insufficient observations",
            validation="independent validation required",
        )
    tables = dict(
        model_selection=decisions,
        candidate_selection_audit=audit,
        pipeline_profiles=profiles,
        pipeline_routing=routes,
        checkpoint_manifest=list(checkpoints.values()),
        calibration_manifest=cal,
        camera_requirements=table("camera"),
        reproducibility_manifest=repro,
        scientific_limitations=[
            {k: x[k] for k in ["id", "method", "protocol", "limitation", "status", "result_id"]}
            for x in decisions
        ],
    )
    for name, rows in tables.items():
        emit(out / ("final_" + name + ".csv"), rows)
    summary = dict(
        thermal_geometry_froc25=geo,
        snapshot="480bada",
        historical_candidates=len(audit),
        profiles=len(profiles),
        checkpoints=len(checkpoints),
        roles=Counter(x["status"] for x in decisions),
        fp_budget=BUDGET,
        routes=len(routes),
        run=online_id,
        prior_sheets=110,
        added_sheets=6,
        field_validated=False,
        asset_sha256={k: sha(d / k) for k in assets},
    )
    dump(out / "final_selection_summary.json", summary)
    return tables, summary


def main():
    import wandb

    d = Path(os.environ["LOGXY_ROOT"])
    out = B / "final_selection_20261213"
    config = Path("configs/final_selection")
    if out.exists() or config.exists():
        raise FileExistsError("Use an isolated output tree")
    with wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project="logxy",
        group="final_selection",
        name="final_selection_evidence_20261213",
        mode="online",
        dir=os.environ["LOGXY_EXPERIMENT_TRACKING_ROOT"],
        settings=wandb.Settings(console="off", disable_git=True, save_code=False),
    ) as run:
        if run.offline:
            raise RuntimeError("Online tracking required")
        print(run.url, flush=True)
        tables, summary = generate(d, out, config, run.id)
        for k, v in summary.items():
            if type(v) in (float, int):
                run.summary[k] = v
        for name, fields in [
            ("model_selection", "method protocol status R25 R50 AP50 FROC25 FP25 FP50"),
            ("candidate_selection_audit", "candidate original_family status evidence_quality"),
        ]:
            cols = fields.split()
            run.log(
                {
                    name: wandb.Table(
                        columns=cols,
                        data=[[str(r[k]) if r[k] != "" else None for k in cols] for r in tables[name]],
                    )
                }
            )


if __name__ == "__main__":
    main()
