"""Conservative source-specific labels, independent of metric comparisons."""

import json


def enrich(rows, original, benchmark_root):
    hashes = json.loads(next(benchmark_root.rglob("mr27b_summary.json")).read_text())["checkpoint_hashes"]
    for row in rows:
        key = row["result_id"]
        a = original[key]
        stage = row["experiment_id"]
        dataset = {
            "mr03": "WiSARD sample",
            "mr08": "AOS 4024677",
            "mr18a": "AOS 6382373",
            "mr18b": "AOS 4024677",
            "mr18c": "AOS 4024677",
            "mr25": "AOS 4024677",
            "mr20a": "IAOS 6966437",
            "mr20b": "Camera arrays 5680949",
            "phase16c5": "POP",
            "phase16a8": "ForestPersons",
            "phase16a4": "ForestPersons",
            "phase14": "ForestPersons",
            "phase12": "ForestPersons",
            "mr26b": "AOS 4024677",
        }.get(stage, "")
        if "synthetic" in key:
            dataset = "Synthetic " + stage.upper()
        if stage == "mr21" and not dataset:
            dataset = {
                "aos": "AOS 4024677",
                "forestbelongings": "ForestBelongings",
                "zenodo7867080": "Simulated SAAI 7867080",
                "pop": "POP",
            }.get(key.split("_")[0], "")
        if stage == "mr26":
            if "_real_iaos" in key:
                dataset = "IAOS 6966437"
            if "_multiview" in key:
                dataset = "AOS 4024677"
            if "_temporal" in key:
                dataset = "Synthetic MR20A"
        if stage == "mr24":
            family = a.get("family", a.get("benchmark", ""))
            if "rgb" in family:
                dataset = "ForestPersons"
            if "ir_" in family:
                dataset = "ForestPersonsIR"
            if "pop" in family:
                dataset = "POP"
            if "aos" in family:
                dataset = "AOS 6382373"
            row["subset"] = row["subset"] or family
            if "sha256_prefix" in a:
                row["checkpoint"] = ""
                row["source_digest_prefix"] = a["sha256_prefix"]
        if stage == "mr26b" and "tile_seam" in key:
            dataset = "POP"
        row["dataset"] = row["dataset"] or dataset
        if not row["architecture"]:
            row["architecture"] = next(
                (
                    a[k]
                    for k in [
                        "arm_id",
                        "architecture",
                        "pipeline_id",
                        "branch",
                        "tracker_type",
                        "label",
                        "candidate_id",
                        "variant",
                        "optimizer",
                        "algorithm",
                        "system_id",
                    ]
                    if a.get(k)
                ),
                "",
            )
            if a.get("first") and a.get("second"):
                row["architecture"] = a["first"] + " vs " + a["second"]
        if stage in ("mr28", "mr27b", "mr29", "mr30", "mr07"):
            if a.get("model") in hashes:
                row["checkpoint"] = hashes[a["model"]][:12]
            if a.get("rgb_model") in hashes and a.get("thermal_model") in hashes:
                row["checkpoint"] = " + ".join(hashes[a[k]][:12] for k in ["rgb_model", "thermal_model"])
        if stage == "mr07":
            if a.get("method") == "A_rgb_only":
                row["modality"] = "RGB"
            if a.get("method") == "A_thermal_only":
                row["modality"] = "thermal"
        if stage == "mr24" and "calibration" in key:
            row["iou"] = a["iou_threshold"]
        if stage == "mr23":
            row["modality"] = "thermal"
        if stage in ("mr18a", "mr18b", "mr18c", "mr25", "mr08") and "synthetic" not in key:
            row["modality"] = row["modality"] or "thermal"
        if stage == "mr18a":
            row["representation"] = "integral"
        if (
            stage in ("mr25", "mr18b", "mr18c", "mr08", "mr28")
            and "synthetic" not in key
            and not row["subset"]
        ):
            row["subset"] = "AOS non-TEST, source row defines averaging"
        row["confidence_threshold"] = row["confidence_threshold"] or next(
            (
                a[k]
                for k in (
                    "conf_thr",
                    "selected_threshold",
                    "cal_conf_thr",
                    "cal_thr_0425",
                    "score_thr",
                    "source_thr",
                )
                if a.get(k)
            ),
            "",
        )
        if stage == "mr28" and a.get("pipeline_id") == "C2_rgb_integral":
            row["representation"] = "matched RGB integral"
        if stage == "mr28" and "unimodal" in key:
            row["view_mode"] = "single" if row["views"] == 1 else "multiple"
        if stage == "mr28" and "model_pair" in key:
            row["subset"] = "O1-O6 with separate empty controls"
        if stage == "mr30" and "final_candidate" in key:
            row.update(
                moving_R25=a["moving_R25"],
                moving_FP25=a["moving_FP25"],
                moving_AP50=a["moving_AP50"],
                moving_FROC25=a["moving_FROC25"],
            )
        if stage == "mr28" and "scene_breakdown" in key:
            row["subset"] = a["scene"] + " " + a["split"]
        if stage == "mr25" and a.get("scene"):
            row["subset"] = a["scene"]
