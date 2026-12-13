"""Rebuild the MR-13 snapshot from an unchanged d54372c input tree. No model imports."""

import csv, json, re, hashlib, subprocess, os, math, collections, itertools
from pathlib import Path
from statistics import mean

B = Path("docs/benchmarks")
BASE = "d54372c"
HERE = Path(__file__).parent
OUT = Path(os.environ.get("MR13_OUT", B / "mr13_consolidation_20261213"))
D = Path(os.environ.get("LOGXY_ROOT", "."))
SLUG = "canberkandemir23-politecnico-di-torino/logxy"


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe(v):
    return re.sub(r"/(?:Users|home)/[^/\s]+/", "~/", str(v)).replace("\x00", "")


def write(name, rows):
    assert rows, name
    with (OUT / f"mr13_{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: safe(v) if v is not None else "" for k, v in r.items()})


def git(*a):
    return subprocess.check_output(["git", *a], text=True)


def pick(r, *keys):
    for k in keys:
        if k in r and str(r[k]).lower() not in ("nan", "none", "null", "na", "n/a", "unavailable", ""):
            return r[k]
    return ""


def dig(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def history():
    changes = {}
    for s in git(
        "log",
        "--format=!%h",
        "--name-only",
        BASE,
        "--",
        str(B),
        "docs/reports",
        "docs/experiment_registry",
        "configs",
    ).splitlines():
        if s.startswith("!"):
            commit = s[1:]
        elif s:
            changes.setdefault(s, commit)
    return changes


def snapshot(dest):
    import wandb

    with open(dest, "x") as f:
        for r in wandb.Api(timeout=60).runs(SLUG, per_page=100):
            print(
                json.dumps(
                    [
                        r.id,
                        r.name,
                        r.state,
                        r.created_at,
                        r.group,
                        r.tags,
                        r.summary._json_dict,
                        {},
                        r.commit,
                    ],
                    default=str,
                ),
                file=f,
            )


def reconcile(reg, runs, book, paths):
    old = {x[0]: str(x[5]).lower() == "true" for x in book}
    exp = D / "experiment_tracking/exports/20261208T225440Z"
    assert {r["run_id"] for r in read(exp / "wandb_runs.csv") if r["accepted_primary"].lower() == "true"} == {
        i for i in old if old[i]
    }
    ids = {r[0] for r in runs}
    assert len(ids) == len(runs) and ids >= old.keys()
    refs = collections.defaultdict(list)
    for p, s in [(r["id"], str(r)) for r in reg] + [(str(p), p.read_text(errors="replace")) for p in paths]:
        for i in ids.intersection(re.findall(r"(?<![a-zA-Z0-9])[a-z0-9]{8}(?![a-zA-Z0-9])", s)):
            refs[i].append(p)
    out = []
    for i, n, state, date, group, tags, summary, _, commit in runs:
        key = n.lower()
        links = [x for x in refs[i] if x.startswith("E")]
        accepted = [x for x in links if reg[int(x[1:]) - 1]["status"].startswith("completed")]
        if state in ("killed", "preempted") or "interrupt" in key:
            role = "interrupted"
        elif state in ("crashed", "failed"):
            role = "failed or crashed"
        elif state != "finished":
            role = "unverified"
        elif re.search("smoke|write.check|connectivity", key):
            role = "smoke test"
        elif any(
            i in r["metrics_or_notes"].split("prior aborted", 1)[-1]
            for r in reg
            if "prior aborted" in r["metrics_or_notes"]
        ):
            role = "interrupted"
        elif re.search(
            "historical-benchmark|mr24_historical|aggregate|retrospective|historical_recovery|paired_statistics|consolidat",
            key,
        ):
            role = "retrospective aggregation"
        elif "reproduc" in key:
            role = "reproduction"
        elif i == "adwd7ttp" or "superseded" in key:
            role = "superseded"
        elif re.search("diagnostic|debug|sanity|probe", key):
            role = "diagnostic"
        elif re.search(
            "uncertainty|sensitivity|_raw_|_epoch|_eval_|calibration_train|_quality_train", key
        ) and not old.get(i):
            role = "diagnostic"
        elif accepted or old.get(i):
            role = "primary accepted"
        else:
            role = "unverified"
        out.append(
            dict(
                run_id=i,
                name=n,
                state=state,
                role=role,
                created=date,
                legacy_primary=old.get(i, ""),
                completed_registry=" ".join(accepted),
                registry=" ".join(links),
                evidence=" ".join(x for x in refs[i] if x.startswith("docs/")),
                git_commit=commit,
                summary_keys=len(summary),
            )
        )
    return out


def nodes(obj, path=""):
    if isinstance(obj, dict):
        leaf = {k: v for k, v in obj.items() if not isinstance(v, (dict, list))}
        if any(type(x) in (float, int) for x in leaf.values()):
            yield path, leaf
        for k, v in obj.items():
            yield from nodes(v, path + "/" + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from nodes(v, path + "/" + str(i))


def normalize(p, line, r, commit, run):
    group = p.stem.split("_2026")[0]
    stage = p.relative_to(B).parts[0].split("_")[0]
    family = pick(r, "family", "protocol", "regime")
    model = pick(
        r,
        "pipeline_label",
        "descriptive_name",
        "display_name",
        "model_name",
        "pair_label",
        "model",
        "model_family",
        "method_label",
        "descriptive_system",
        "arm",
        "strategy",
        "short_label",
        "experiment",
        "method",
        "system",
        "pipeline",
        "run_id",
    )
    method = pick(
        r,
        "method",
        "fusion_method",
        "mode",
        "arm_id",
        "variant",
        "configuration",
        "parameter",
        "approach",
        "representation",
        "schedule_type",
        "arm",
        "pipeline_id",
    )
    dataset = pick(r, "dataset", "dataset_id", "target_eval_dataset", "domain")
    subset = pick(
        r,
        "split",
        "eval_split",
        "eval_set",
        "subset",
        "scene",
        "slice",
        "comparison_mode",
        "group",
        "regime",
        "domain",
        "protocol",
    )
    cal = pick(r, "threshold_protocol", "threshold_source", "cal_spec", "protocol")
    status = pick(r, "status", "comparison_status") or "reported"
    grade = "C"
    limitation = "Descriptive only. Retain source conditions and native units."
    if stage == "mr24" and "sar_all" in group:
        dataset = {
            "1": "ForestPersons",
            "2": "ForestPersons",
            "3": "ForestPersons",
            "3b": "ForestPersons",
            "4": "ForestPersons",
            "5": "ForestPersonsIR",
            "6a": "POP",
            "6b": "POP",
            "7": "AOS",
        }.get(family.split("_")[0], family)
        subset = family
        cal = "source locked + retrospective ranked"
        grade = "B"
        if family.startswith("1_"):
            grade = "A"
        limitation = "Previously exposed. Compare only within matched split and training budget."
    if stage == "mr28":
        dataset = "AOS 4024677"
        subset = subset or "O1-O6 and F8/F10 empty controls"
        if "LOSO_R25" in r:
            cal = "6 positive LOSO folds + pooled rank"
        if "pipeline_comparison" in group:
            grade = "B"
        limitation = "Repeated references. Inputs and fusion differ. Empty controls separate."
    if stage in ("mr29", "mr30", "mr22") and not re.search("audit|official|alignment_real", group):
        dataset = "Synthetic " + stage.upper()
        limitation = "Simulated. Repeated settings share worlds."
        if "final_candidate" in group:
            grade = "B"
            cal = "12 calibration scenes. Fixed + pooled rank"
    if stage == "mr27b" and "domain" in r:
        dataset = "AOS 4024677" if "Real" in r["domain"] else "Synthetic"
        limitation = "Software stress. Repeated views, no native camera validation."
        if "Real" in r["domain"]:
            cal = "TRAIN fixed, O6 VALID"
    if stage in (
        "phase5",
        "phase7",
        "phase8",
        "phase8b",
        "phase16c6",
        "phase16c7",
        "mr23",
        "phase16a2",
        "phase16a11",
    ):
        dataset = dataset or "ForestPersonsIR"
    if stage in ("phase13", "phase16a1", "phase16a16", "phase16c3"):
        dataset = dataset or "ForestPersons"
    if group.startswith("mr26b_pop"):
        dataset = "POP"
    if not model and not dataset:
        grade = "D"
    x = " ".join(map(str, [model, method])).lower()
    backbone = pick(r, "backbone") or (
        "DINOv3" if re.search("dinov3|mvr|dino.?unet", x) else "YOLO11s" if "yolo11s" in x else ""
    )
    head = pick(r, "head", "decoder") or (
        "Dino U-Net" if re.search("dino.?unet", x) else "FCOS" if "fcos" in x or "mvr" in x else ""
    )
    modality = pick(r, "modality")
    if not modality:
        if "rgb" in x and "thermal" in x:
            modality = "RGB + thermal"
        elif "thermal" in x or dataset == "ForestPersonsIR" or dataset == "POP":
            modality = "thermal"
        elif "rgb" in x or dataset == "ForestPersons":
            modality = "RGB"
    views = pick(r, "total_views", "N_views", "n_views", "num_views", "k_views", "N")
    if "single" in x and "single_drone" not in x:
        views = 1
    if stage in ("mr28", "mr29", "mr30") and ("pipeline_comparison" in group or "final_candidate" in group):
        views = (
            1
            if str(pick(r, "system_id", "pipeline_id", "system")).startswith(("A_", "B_", "E_single"))
            else 16
        )
        if str(pick(r, "system_id", "pipeline_id", "system")).startswith(("D_", "B_", "C_seq")):
            modality = "thermal"
        if str(pick(r, "system_id", "pipeline_id", "system")).startswith(
            ("F_", "F1", "F2", "F3", "G_", "H_", "E_")
        ):
            modality = "RGB + thermal"
    budget = pick(r, "fp_budget", "cal_budget", "calibration_fp_budget")
    loso = pick(r, "LOSO_R25", "loso_R25")
    return dict(
        result_id=f"{group}#{line}",
        experiment_id=stage,
        experiment_name=group.replace("_", " "),
        architecture=model,
        backbone=backbone,
        head_decoder=head,
        checkpoint=pick(r, "checkpoint", "checkpoint_sha256", "checkpoint_hash"),
        training=pick(
            r, "training_budget", "training_images", "train_images", "training_set", "source_training_dataset"
        ),
        modality=modality,
        dataset=dataset,
        subset=subset,
        representation=pick(r, "representation", "view_type", "image_representation"),
        view_mode=("single" if str(views) == "1" else "multiple") if views else "",
        views=views,
        fusion_or_condition=method,
        calibration=cal,
        confidence_threshold=pick(
            r,
            "locked_thr",
            "threshold",
            "cal_thr",
            "fixed_threshold",
            "operating_threshold",
            "source_threshold",
        ),
        iou=pick(r, "iou_matching", "iou") or ("per suffix" if "AP25" in r else ""),
        fp_budget=budget,
        observations=pick(r, "n_images", "images", "num_images", "target_evaluation_images", "num_frames")
        or (30 if stage == "mr28" and "LOSO_R25" in r else ""),
        person_annotations=pick(r, "n_gt", "total_gt", "num_gt", "gt", "person_boxes")
        or (192 if stage == "mr28" and "LOSO_R25" in r else ""),
        AP_native=pick(r, "AP", "ap"),
        COCO_AP=pick(r, "COCO_AP") if stage not in ("mr24", "mr28") else pick(r, "COCO_AP", "AP"),
        AP25=pick(r, "AP25"),
        AP50=pick(r, "AP50", "ap50"),
        AP75=pick(r, "AP75", "ap75"),
        AR100=pick(r, "AR100", "AR@100", "ar100"),
        legacy_recall=pick(r, "recall", "Recall"),
        R25=pick(r, "R25"),
        R50=pick(r, "R50"),
        R75=pick(r, "R75"),
        LOSO_R25=loso,
        LOSO_R50=pick(r, "LOSO_R50", "loso_R50"),
        FROC25_0425=pick(r, "FROC25_0425"),
        FROC50_0425=pick(r, "FROC50_0425"),
        FROC75_0425=pick(r, "FROC75_0425"),
        FP25=pick(r, "FP25_img", "FP25"),
        LOSO_FP25=pick(r, "LOSO_FP25", "loso_FP25"),
        FP50=pick(r, "FP50_img", "FP50"),
        FP_native=pick(r, "FP_per_image", "fp_per_image", "false_positives_per_image"),
        empty_FP=pick(r, "empty_FP_at_sel_thr", "empty_fp", "loso_empty_FP25"),
        category=grade,
        limitations=limitation,
        status=status,
        source=str(p),
        source_row=line,
        wandb=run,
        git_commit=commit,
    )


def paired(deltas):
    """Exact empirical pairs bootstrap, equal weight per scene, no prediction access."""
    assert len(deltas) == 6
    values = sorted(sum(sample) / 6 for sample in itertools.product(deltas, repeat=6))
    return [
        round(100 * x, 4)
        for x in (mean(deltas), values[int(0.025 * len(values))], values[int(0.975 * len(values))])
    ]


def audit(tables, runs, wb):
    stats = []
    scene = tables["mr28_scene_breakdown"]
    for key in sorted({r["pipeline_id"] for r in scene} - {"D_exact_mr25"}):
        for metric in ("R25", "R50", "FP25"):

            def values(k):
                return {r["scene"]: float(r[metric]) for r in scene if r["pipeline_id"] == k}

            a, b = values(key), values("D_exact_mr25")
            assert a.keys() == b.keys()
            est, low, high = paired([a[k] - b[k] for k in sorted(a)])
            stats.append(
                dict(
                    comparison=key + " minus thermal geometry",
                    sample="6 LOSO scenes / 30 views / 192 annotations",
                    metric=metric,
                    unit="per 100 images" if metric == "FP25" else "percentage points",
                    estimate=est,
                    low95=low,
                    high95=high,
                    source="mr28_scene_breakdown",
                    limits="46656 ordered scene resamples, shared calibration folds, rounded inputs. Exploratory.",
                )
            )
    for r in next(v for k, v in tables.items() if k.startswith("mr24_paired")):
        stats.append(
            dict(
                comparison=r["first"] + " minus " + r["second"],
                sample=r["benchmark"] + " / " + r["n_groups"] + " groups",
                metric=r["metric"],
                unit="percentage points",
                estimate=r["diff_pp"],
                low95=r["ci95_low_pp"],
                high95=r["ci95_high_pp"],
                source="mr24_paired_bootstrap_gaps",
                limits="Historical group bootstrap. See simultaneous intervals in source.",
            )
        )
    for r in tables["mr30_final_candidate_comparison"]:
        stats.append(
            dict(
                comparison=r["descriptive_name"] + " minus sequential thermal",
                sample="6 matched worlds / 18 moving targets",
                metric="locked R25",
                unit="fraction",
                estimate=r["moving_delta_R25_vs_SeqTh"],
                low95=r["moving_delta_CI95_low"],
                high95=r["moving_delta_CI95_high"],
                source="mr30_final_candidate_comparison",
                limits="12 calibration scenes. Synthetic only, trajectories share settings.",
            )
        )
    write("statistical_evidence", stats)
    checks = []
    for tag, group, section, fields in [
        (
            "mr28",
            "pipeline_comparison",
            "pipeline_headlines",
            "LOSO_R25 LOSO_R50 LOSO_FP25 AP25 AP50 FROC25_0425 FROC50_0425 empty_FP_at_sel_thr",
        ),
        (
            "mr29",
            "final_candidate_comparison",
            "pooled_20_to_85_occ_summary",
            "AP50 FROC25_0425 FROC50_0425 R25 FP25",
        ),
        (
            "mr30",
            "final_candidate_comparison",
            "final_candidate_comparison",
            "moving_R25 moving_FP25 moving_FROC25 moving_AP50",
        ),
        ("mr27b", "altitude_depth_robustness", "baseline", "R25 FP25 AP50 FROC25_0425"),
    ]:
        data = json.loads(next(B.rglob(tag + "_summary.json")).read_text())
        rid = data.get("run_id") or data["wandb"]["run_id"]
        summary = runs[rid]
        native = tables[tag + "_" + group]
        for i, r in enumerate(native):
            if tag == "mr27b" and (
                not r["domain"].startswith("Real")
                or r["parameter"] not in ["nominal", "sparse", "altitude_pct"]
            ):
                continue
            key = next(iter(r)) if tag != "mr27b" else "method"
            matches = [
                v
                for v in data[section]
                if v[key] == r[key]
                and (tag != "mr27b" or v["domain"] == r["domain"] and v["parameter"] == r["parameter"])
            ]
            for field in fields.split():
                if r[field] == "":
                    continue
                scalar = ""
                if tag == "mr28" and r[key] in ("D_exact_mr25", "F_P1_mm_then_mv_loc"):
                    scalar = ("mr25_exact_" if r[key] == "D_exact_mr25" else "mr28_best_") + field
                if tag == "mr30":
                    scalar = (
                        {
                            "C_seq_thermal_mv": {
                                "moving_R25": "seq_moving_recall_locked",
                                "moving_FROC25": "seq_th_moving_froc25",
                            },
                            "D_sync_thermal_swarm": {
                                "moving_R25": "sync_moving_recall_locked",
                                "moving_FROC25": "sync_th_swarm_moving_froc25",
                            },
                            "F3_sync_mv_mm_max_loc": {"moving_AP50": "sync_max_loc_moving_ap50"},
                        }
                        .get(r[key], {})
                        .get(field, "")
                    )
                    if scalar:
                        scalar = "mr30/" + scalar
                if tag == "mr29":
                    stem = {"D": "mr25", "F": "max_recall_F", "G": "wbf_G", "H": "max_loc_H"}.get(r[key][0])
                    if stem:
                        scalar = "mr29/" + stem + "_syn_" + field.lower().replace("_0425", "")
                if tag == "mr27b" and r["parameter"] == "nominal" and i in (2, 3, 5):
                    scalar = f"mr27b/Real_{ {2:0,3:2,5:1}[i] }_{field}"
                remote = summary.get(scalar)
                j = matches[0].get(field) if matches else None
                for v in (j, remote):
                    if v is not None:
                        assert math.isclose(float(v), float(r[field]), abs_tol=0.00001), (
                            tag,
                            i,
                            field,
                            v,
                            r[field],
                        )
                checks.append(
                    dict(
                        result_id=f"{tag}_{group}#{i+2}",
                        method=r[key],
                        condition=r.get("parameter", "") + " " + r.get("value", ""),
                        metric=field,
                        csv=r[field],
                        json=j,
                        wandb=remote,
                        run=rid,
                        scalar=scalar if remote is not None else "",
                    )
                )
    rows = next(v for k, v in tables.items() if k.startswith("mr24_sar_all"))
    for i, r in enumerate(rows):
        for f in ("AP25", "AP50", "AP75", "R25", "R50", "FP50_img", "FROC25_0425"):
            rid = "qh93g40r"
            prefix = (
                r["run_id"]
                .replace("rgb_h1200_", "rgb_h1200/")
                .replace("ir_val600_", "ir_val600/")
                .replace("rgb_h1200/yolo11s", "rgb_h1200/yolo")
            )
            if prefix.startswith("rgb_h1200/"):
                prefix = prefix.replace("_mvr", "")
            scalar = prefix + "_" + f
            remote = runs[rid].get(scalar)
            if remote is not None:
                assert abs(float(remote) - float(r[f])) < 1e-5
            checks.append(
                dict(
                    result_id=f"mr24_sar_all_families#{i+2}",
                    method=r["model_name"],
                    condition=r["family"],
                    metric=f,
                    csv=r[f],
                    json=None,
                    wandb=remote,
                    run=rid,
                    scalar=scalar if remote is not None else "",
                )
            )
    locations = {"mr24": (51, 0), "mr28": (71, 5), "mr29": (73, 1), "mr30": (75, 1), "mr27b": (78, 22)}
    cache = {k: list(wb.worksheets[n].values) for k, (n, _) in locations.items()}
    for c in checks:
        stage = c["result_id"].split("_")[0]
        start = locations[stage][1]
        pos = int(c["result_id"].split("#")[1]) - 1 + start
        heads = [str(x).replace(" ", "_") for x in cache[stage][start]]
        if c["metric"] in heads:
            val = cache[stage][pos][heads.index(c["metric"])]
            assert math.isclose(float(c["csv"]), float(val), abs_tol=0.00001), (c, val)
            c["workbook"] = val
    write("numerical_checks", checks)
    return checks


def report_index(paths):
    """Retain report-only metrics and cross-checks separately from benchmark counts."""
    out = []
    for p in sorted(paths):
        if p.parent != Path("docs/reports") or p.suffix != ".md":
            continue
        section = ""
        header = None
        for line, text in enumerate(p.read_text().splitlines(), 1):
            if text.startswith("#"):
                section = text.strip("# ")
            if not text.startswith("|"):
                header = None
                continue
            parts = [s.strip().strip("*`") for s in text.strip("|").split("|")]
            if header is None:
                header = parts
                continue
            if len(parts) != len(header) or not re.search(r"\d", text):
                continue
            if not re.search(
                "AP|AR@|recall|FP|loss|dice|precision|IoU|latency|coverage|FROC|AUROC|time|visibility|accuracy|mean|memory|R25|R50|R20|R40",
                " ".join(header),
                re.I,
            ):
                continue
            out.append(
                dict(
                    source=str(p),
                    line=line,
                    section=section,
                    arm=parts[0],
                    native_metrics=" | ".join(k + "=" + v for k, v in zip(header[1:], parts[1:])),
                    commit=paths[p],
                    category="C",
                )
            )
    write("report_evidence", out)
    return len(out)


def build(snapshot_file):
    import openpyxl

    OUT.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(next((D / "outputs").glob("mr27b*/*.xlsx")), read_only=True)
    assert len(wb.sheetnames) == 81
    reg = [
        dict(id=f"E{i:03}", **r)
        for i, r in enumerate(read("docs/experiment_registry/experiments.csv"), 1)
        if r["phase"] != "mr13_consolidation"
    ]
    assert len(reg) == 215
    for r in reg:
        r["record_type"] = (
            "support"
            if r["phase"] in ("infrastructure", "repository")
            or re.search(
                "manifest|download verification|annotation verification|repository|handoff|visualization|readiness|annotation audit",
                r["experiment"],
                re.I,
            )
            else "research or feasibility"
        )

    paths = history()
    paths = {
        Path(k): v for k, v in paths.items() if Path(k).is_file() and k.endswith((".md", ".csv", ".json"))
    }
    write("source_index", [dict(path=str(p), commit=paths[p], sha256=dig(p)) for p in sorted(paths)])
    report_rows = report_index(paths)
    sources = [
        p
        for p in sorted(paths)
        if B in p.parents and p.suffix in (".csv", ".json") and "roadmap" not in p.name
    ]
    runs = [json.loads(line) for line in open(snapshot_file)]
    ids = {r[0]: r[6] for r in runs}
    evidence = reconcile(reg, runs, list(wb.worksheets[1].values)[1:], paths)
    write("wandb_reconciliation", evidence)
    for r in reg:
        r["linked_runs"] = " ".join(x["run_id"] for x in evidence if r["id"] in x["registry"].split())
    write("complete_experiment_inventory", reg)
    tables = {}
    norm = []
    original = {}
    manifest = []
    runmap = {}
    for p in sources:
        if p.suffix == ".json":
            j = json.loads(p.read_text())
            links = set(re.findall(r"(?<![a-z0-9])[a-z0-9]{8}(?![a-z0-9])", str(j))) & ids.keys()
            wbj = j.get("wandb", {}) if isinstance(j, dict) else {}
            if isinstance(wbj, dict) and wbj.get("run_id") in ids:
                links = {wbj["run_id"]}
            if len(links) == 1:
                runmap[p.relative_to(B).parts[0].split("_")[0]] = next(iter(links))
    for p in sources:
        stage = p.relative_to(B).parts[0].split("_")[0]
        start = len(norm)
        if p.suffix == ".csv":
            rows = read(p)
            tables[p.stem] = rows
            records = list(enumerate(rows, 2))
        else:
            records = list(nodes(json.loads(p.read_text())))
        for line, r in records:
            if p.suffix == ".json" and not re.match("phase(10[b-e]|11_|12_|[234][a-z]?_|16c2)", p.name):
                continue
            if re.search(
                "mr29_unimodal_vs|mr27b_fusion_robustness|mr27b_final_candidate|inventory|remaining_experiments|official_|metadata|specifications|requirements|compatibility_check|source_inventory|dataset_overlap|feasibility|training_history|pairing_audit|^mr27a|^mr28_final_candidate",
                p.name,
            ):
                continue
            if not any(re.fullmatch(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(x)) for x in r.values()):
                continue
            run = next(
                (x for x in r.values() if x in ids), runmap.get(stage, "") if stage.startswith("mr") else ""
            )
            row = normalize(p, line, r, paths[p], run)
            if row["status"].lower() == "blocked" or row["architecture"] == "not_executed":
                continue
            if "Blocked" in str(r.get("category")):
                continue
            if stage == "mr27b" and r.get("parameter") == "nominal" and "altitude_depth" not in p.name:
                continue
            row["checkpoint"] = pick(r, "sha256_prefix", "sha256_12") or row["checkpoint"]
            row["native_additional_values"] = json.dumps(
                {
                    k: v
                    for k, v in r.items()
                    if re.fullmatch(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", str(v))
                    and k
                    not in (
                        "AP",
                        "AP25",
                        "AP50",
                        "AP75",
                        "AR100",
                        "R25",
                        "R50",
                        "R75",
                        "FP25",
                        "FP50",
                        "COCO_AP",
                        "FROC25_0425",
                        "FROC50_0425",
                        "FROC75_0425",
                        "LOSO_R25",
                        "LOSO_R50",
                        "LOSO_FP25",
                    )
                },
                separators=(",", ":"),
            )
            if p.suffix == ".json":
                if not re.search(
                    r"ap|auc|recall|^r\d|precision|dice|iou|froc|false_positive|fp_|accuracy|loss|alerts|confidence|sensitivity|_rate|mae|hd95|count",
                    ",".join(r),
                    re.I,
                ):
                    continue
                row["subset"] = str(line)
                row["architecture"] = row["architecture"] or str(line).split("/")[-1]
            if stage == "mr24" and "sar_all" in p.name:
                row["view_mode"] = "single" if not r["family"].startswith("7_") else "integral"
                row["representation"] = "integral" if r["family"].startswith("7_") else "frame"
                row["views"] = 1 if row["view_mode"] == "single" else ""
            if stage in ("mr28", "mr29", "mr30") and (
                "pipeline_comparison" in p.name or "final_candidate" in p.name
            ):
                mod = row["modality"]
                row["backbone"] = "DINOv3"
                row["head_decoder"] = {"RGB": "LoRA Full-MVR FCOS", "thermal": "Dino U-Net pseudo-mask"}.get(
                    mod, "RGB LoRA FCOS + thermal Dino U-Net pseudo-mask"
                )
                row["representation"] = (
                    "matched RGB integral + thermal geometry"
                    if "P2b" in str(r.get("pipeline_id"))
                    else "calibrated views" if row["views"] == 16 else "frame"
                )
                row["fp_budget"] = "0.425 calibration"
            if not row["architecture"]:
                row["category"] = "D"
            if stage == "mr27b":
                row["architecture"] = pick(r, "method", "model") or row["architecture"]
                row["fusion_or_condition"] = str(r.get("parameter", "")) + " " + str(r.get("value", ""))
            if stage in ("mr29", "mr30") and "final_candidate" in p.name:
                row["checkpoint"] = {
                    "RGB": "67cca34f",
                    "thermal": "2fede9b9",
                    "RGB + thermal": "67cca34f + 2fede9b9",
                }.get(row["modality"], "")
            if stage == "mr28" and r.get("pipeline_id") == "C2_rgb_integral":
                row["representation"] = "matched RGB integral"
            if "mr28_model_pair" in p.name:
                row["subset"] = "O1-O6 with separate empty controls"
            if "mr28" in stage and "model_pair" in p.name:
                row["modality"] = "RGB + thermal"
            if "mr28_unimodal" in p.name:
                row["views"] = 1 if "single" in r["representation"] else 16
            if "mr30_final" in p.name:
                row["architecture"] = r["descriptive_name"]
            if "mr29" in stage and "regime" in r:
                row["subset"] = r["regime"]
            if stage in ("phase3b", "phase3c"):
                row["dataset"] = "ISIC 2016"
            if stage == "phase11":
                row["dataset"] = "ForestPersonsIR" if "thermal" in str(line) else "ForestPersons"
            if stage in ("phase2", "phase4"):
                row["dataset"] = "ForestPersonsIR"
            if stage.startswith("phase10"):
                row["dataset"] = "ForestBelongings"
            if stage in ("phase16c1",):
                row["dataset"] = "ForestPersons"
                row["subset"] = "holdout1200"
            if stage == "mr07" and "Dataset_A" in r.get("dataset", ""):
                row["representation"] = "integral"
            if stage == "mr07" and "Dataset_B" in r.get("dataset", ""):
                row["representation"] = "raw"

            if stage == "mr28" and r.get("pipeline_id", "").startswith("S"):
                row["modality"] = "thermal" if r["pipeline_id"].startswith("S1") else "RGB + thermal"
            if stage == "mr28" and "pipeline_comparison" in p.name:
                row["checkpoint"] = {
                    "RGB": "67cca34f",
                    "thermal": "2fede9b9",
                    "RGB + thermal": "67cca34f + 2fede9b9",
                }.get(row["modality"], "")
            if stage == "mr30" and "final_candidate" in p.name:
                row["subset"] = "12 pooled including 6 moving. Prefix marks subset."
            if stage == "phase16c2":
                row["dataset"] = "AIResQ"
            if stage == "mr07":
                row["modality"] = (
                    "RGB + thermal"
                    if r.get("method", "") not in ("A_rgb_only", "A_thermal_only") and r.get("pair_id")
                    else row["modality"]
                )
            if stage == "mr24" and "sar_all" in p.name:
                row["modality"] = "RGB" if r["family"][0] in "1234" else "thermal"
            if not row["wandb"] and p.suffix == ".json" and stage in runmap:
                row["wandb"] = runmap[stage]

            row["conditions"] = " | ".join(
                str(k) + "=" + str(v)
                for k, v in r.items()
                if v != ""
                and k
                in "group regime pose altitude altitude_m fov_deg parameter value mode approach variant trajectory speed_mps schedule_type factor_group occ_nominal comparison_mode scene category subset configuration arm_id method pair_id system model run_id".split()
            )
            norm.append(row)
            original[row["result_id"]] = r
        manifest.append(
            dict(
                path=str(p),
                source_records=len(records),
                indexed=len(norm) - start,
                sha256=dig(p),
                commit=paths[p],
                linked_runs=" ".join(x["run_id"] for x in evidence if str(p) in x["evidence"].split()),
            )
        )
    assert len(original) == len(norm)
    from metadata import enrich

    enrich(norm, original, B)
    write("normalized_benchmark", norm)
    write("result_provenance", manifest)
    write(
        "research_timeline",
        [
            dict(commit=x[:7], date=x[8:18], milestone=x[19:])
            for x in git("log", "--reverse", "--format=%h %as %s", BASE).splitlines()
        ],
    )
    checks = audit(tables, ids, wb)
    summary = dict(
        snapshot=BASE,
        registry=len(reg),
        report_table_rows=report_rows,
        completed_status=sum(r["status"].startswith("completed") for r in reg),
        research_records=sum(r["record_type"] != "support" for r in reg),
        states=collections.Counter(r["state"] for r in evidence),
        roles=collections.Counter(r["role"] for r in evidence),
        legacy_primary=sum(bool(r["legacy_primary"]) for r in evidence),
        normalized_source_records=len(norm),
        sources=len(manifest),
        checks=len(checks),
        workbook_checks=sum("workbook" in r for r in checks),
        json_checks=sum(r["json"] != None for r in checks),
        wandb_checks=sum(r["wandb"] != None for r in checks),
    )
    print(summary)
    from synthesis import synthesize

    synthesize(norm, original, reg, tables, summary)
    (OUT / "mr13_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
