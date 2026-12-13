"""Comparison membership is explicit. Rows point back to the immutable benchmark archive."""

import csv, re
from pathlib import Path
from consolidate import write, pick


def curated(name):
    with open(Path(__file__).with_name(name + ".psv")) as f:
        return list(csv.DictReader(f, delimiter="|"))


def synthesize(norm, raw, reg, tables, summary):
    idx = {r["result_id"]: r for r in norm}

    def subset(pattern):
        return [r for k, r in idx.items() if re.search(pattern, k)]

    for name in [
        "dataset_inventory",
        "metric_definitions",
        "comparability_audit",
        "metric_discrepancies",
        "paper_evidence",
    ]:
        rows = curated(name)
        if name == "dataset_inventory":
            for d in tables["mr27a_dataset_metadata_inventory"]:
                rows.append(
                    dict(
                        dataset=d["official_name"],
                        source=d["zenodo_or_host_id"],
                        size=d["total_gb"] + " GB" if d["total_gb"] else "",
                        annotations=d["has_person_boxes_or_masks"],
                        partitions=d["train_val_test_splits"],
                        geometry=d["has_intrinsics_extrinsics"],
                        use="Official inventory only here. See separate use rows.",
                        restriction="No TEST access",
                    )
                )
        write(name, rows)
    candidates = []
    for spec in curated("candidates"):
        k = spec["result_id"]
        r = idx[k]
        a = raw[k]
        candidates.append(
            dict(
                **spec,
                recall25=pick(a, "moving_R25", "LOSO_R25", "loso_R25", "R25", "mr25_R25_at_cal"),
                recall50=pick(a, "moving_R50", "LOSO_R50", "loso_R50", "R50"),
                AP50=pick(a, "moving_AP50", "AP50"),
                AP75="" if "moving_AP50" in a else pick(a, "AP75"),
                FROC25_0425=pick(a, "moving_FROC25", "FROC25_0425", "pooled_FROC25_0425", "mr25_FROC25_0425"),
                FROC50_0425=pick(a, "FROC50_0425"),
                FP25=pick(a, "moving_FP25", "LOSO_FP25", "loso_FP25", "FP25_img", "FP25", "mr25_FP25_at_cal"),
                FP50=pick(a, "FP50_img", "FP50"),
                IDF1=pick(a, "obs_IDF1"),
                blind_fraction=pick(a, "oracle_blind_0"),
            )
        )
    write("final_candidate_matrix", candidates)
    negatives = curated("negative_results")
    for r in reg:
        if re.search(
            "no.go|interrupt|feasib|skip|incomplete|blocked|fail|partial|supersed|not_started|prepared",
            r["status"],
            re.I,
        ) or re.search("NO.GO|interrupted|aborted|did not improve", r["metrics_or_notes"], re.I):
            negatives.append(
                dict(
                    method=r["experiment"],
                    benchmark=r["dataset"],
                    result=r["metrics_or_notes"],
                    status=r["status"],
                    evidence=r["id"],
                    interpretation="Registry context. Incomplete arms have no efficacy verdict.",
                    relevance="Historical scope or trade-off",
                )
            )
    write("negative_results", negatives)
    for name, pattern in {
        "rgb": "mr24_sar_all_families#([2-9]|1[0-9]|2[01])$|^phase13_|^phase16a1_|^phase16a15_",
        "thermal": "mr24_sar_all_families#(2[2-9]|3[0-7])$|^phase[56]_|^phase16a6_",
        "yolo_dinov3": "mr24_sar_all|mr28_model_pair|mr07_model_pair|mr29_model_pair",
        "fcos_unet": "mr24_sar_all_families#(2[4-9]|3[0-7]|4[7-9]|50)$|^mr23_four|phase16c[67]_|mr28_model_pair",
        "multiview": "mr28_pipeline|mr25_scene_disjoint|mr28_view_count|mr08_mr17_aos|mr28_model_pair",
        "multimodal": "mr28_pipeline|mr28_model_pair|mr07_fusion|mr29_final|phase9_",
        "simulation": "mr29_final|mr29_sahi|mr30_final|mr22_adaptive|mr22_representative|mr29_environmental",
        "tracking": "mr30_temporal|mr20b_synthetic|phase16b_|mr30_final|mr20a_synthetic_sar",
        "cross_dataset": "phase15_|phase16a3_|phase16a5_|phase16c2_|mr26_cross|phase16a10_|mr24_sar_all_families#(3[89]|4[0-9]|50)$",
        "visibility_pose_altitude": "phase11_|mr29_(environmental|vegetation|occlusion|altitude|moving)|mr26b_pop_altitude|forestbelongings_detector|mr30_visibility|mr08_mr17_aos",
    }.items():
        out = []
        for r in subset(pattern):
            k = r["result_id"]
            core = {
                col: r[col]
                for col in ["result_id", "category", "architecture", "dataset", "subset", "conditions"]
            }
            out.append({**core, **{a: b for a, b in raw[k].items() if a not in core}})
        if name == "visibility_pose_altitude":
            report = next(Path("docs/reports").glob("phase11*md"))
            for i, line in enumerate(report.read_text().splitlines(), 1):
                if re.match(
                    r"^\| (lying|sitting|standing|fall|summer|winter|pose|visibility|20 |40 |70 |100 )", line
                ):
                    out.append(
                        dict(
                            result_id=f"{report.name}#L{i}",
                            category="C",
                            conditions=line,
                            subset=(
                                "Thermal test1376 archived"
                                if "Frozen recall" in "\n".join(report.read_text().splitlines()[:i])
                                and line.startswith(("| pose", "| visibility"))
                                else "RGB holdout1200"
                            ),
                        )
                    )
        write(name + ("_comparison" if name != "visibility_pose_altitude" else ""), out)
    extra = []
    for spec in curated("comparability_audit"):
        for token in spec["records"].split():
            if token.startswith("E"):
                r = reg[int(token[1:]) - 1]
                extra.append(
                    dict(
                        group=spec["comparison"],
                        category=spec["category"],
                        source=token,
                        method=r["experiment"],
                        evidence=r["metrics_or_notes"],
                    )
                )
            else:
                match = subset("^" + token.replace("~", "|"))
                assert match, token
                for r in match:
                    k = r["result_id"]
                    a = raw[k]
                    extra.append(
                        dict(
                            group=spec["comparison"],
                            category=spec["category"],
                            source=k,
                            method=r["architecture"],
                            evidence=" | ".join(
                                f"{x}={v}"
                                for x, v in a.items()
                                if v != ""
                                and x
                                in "model method arm approach regime configuration mode strategy training_budget LOSO_R25 LOSO_FP25 R25 R50 recall FP25 FP25_img FP_per_image AP AP25 AP50 AP75 FROC25_0425 FROC50_0425 moving_R25 moving_FP25 moving_AP50 obs_IDF1 oracle_blind_0 mv_thermal_FROC25_0425 p2b_fused_FROC25_0425".split()
                            ),
                        )
                    )
    write("comparison_groups", extra)
    summary.update(
        comparison_groups=len(curated("comparability_audit")),
        candidate_rows=len(candidates),
        negative_and_scope_records=len(negatives),
        historical_worksheets=81,
        normalized_categories={g: sum(x["category"] == g for x in norm) for g in "ABCD"},
    )
