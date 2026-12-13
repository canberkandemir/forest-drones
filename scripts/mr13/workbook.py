"""Generate workbook tables or append the new OOXML sheets without mutating old parts."""

import copy, re, os, sys, json, zipfile, math, xml.etree.ElementTree as ET
from pathlib import Path
import openpyxl
from openpyxl.utils import get_column_letter
from consolidate import OUT, read


def data(k):
    return read(OUT / f"mr13_{k}.csv")


def native(prefix):
    return read(next(OUT.parent.rglob(prefix + "*.csv")))


def prepare():
    tabs = []

    def add(name, note, rows, keys=""):
        headers = keys.split() if keys else list(rows[0])

        def clean(s):
            if s in ("", "nan", "unavailable", "None"):
                return None
            try:
                return float(s) if re.fullmatch(r"-?(0|[1-9][0-9]*)([.][0-9]+)?", s) and len(s) < 24 else s
            except ValueError:
                return s

        values = [[clean(r.get(k, "")) for k in headers] for r in rows]
        widths = [
            max(112, min(425, max(len(str(r[i])) for r in values) * 6 + 40)) for i in range(len(headers))
        ]
        if sum(widths[:5]) < 940:
            for j in range(min(5, len(widths))):
                widths[j] += int((960 - sum(widths[:5])) / max(1, min(5, len(widths)) - j))
        tabs.append(dict(name=name, note=note, headers=headers, rows=values, widths=widths))

    s = json.loads((OUT / "mr13_summary.json").read_text())
    add(
        "Executive summary",
        "October – December 2026     /     Evidence for review     /     Stage 8 of 10",
        [
            dict(topic=k, finding=v, interpretation=w)
            for k, v, w in [
                (
                    "Evidence",
                    f"{s['registry']} registry entries, {s['normalized_source_records']} source records",
                    "Different units. Counts include descriptive analyses.",
                ),
                (
                    "W&B",
                    f"{sum(s['states'].values())} historical runs, {s['legacy_primary']} legacy primaries",
                    "See audit. Text flags make the previous Boolean count unreliable.",
                ),
                (
                    "RGB",
                    "YOLO11s leads AP50 on holdout1200",
                    "Previously exposed 50 folders. Compare within split.",
                ),
                (
                    "Thermal",
                    "FCOS and YOLO both strong on IR val600",
                    "Dino U-Net pseudo masks transfer better to AOS.",
                ),
                (
                    "AOS",
                    "Rescue maximizes recall with 0.333 FP per reference",
                    "Localization refinement exceeds 0.425. See Fusion order.",
                ),
                (
                    "Motion",
                    "Synchronization improves simulated moving detection",
                    "Six paired worlds only. No official swarm score.",
                ),
                (
                    "Scope",
                    "Preserved 81 historical sheets",
                    "A direct, B controlled difference, C descriptive, D insufficient. Blank means unreported.",
                ),
            ]
        ],
    )
    add(
        "Experiments",
        "Registry scope includes incomplete work and feasibility studies",
        data("complete_experiment_inventory"),
        "id experiment status phase linked_runs dataset checkpoint_or_model primary_outputs metrics_or_notes",
    )
    add(
        "Datasets",
        "Official inventory rows document resources separately from experimental use",
        data("dataset_inventory"),
    )
    add("Metric definitions", "All operating points retain source units", data("metric_definitions"))
    add(
        "Comparability",
        "A direct   /   B partial   /   C descriptive   /   D insufficient",
        data("comparability_audit"),
        "comparison category allowed_scope restriction",
    )
    det = native("mr24_sar_all")
    cols = "model_name family training_budget AP25 AP50 AP75 R25 FP25_img R50 FP50_img FROC25_0425 FROC50_0425 locked_thr n_images total_gt run_id"
    for name, rows in [
        ("RGB detection", det[:20]),
        ("Thermal detection", det[20:36]),
        ("YOLO vs DINOv3", det[:3] + det[22:28]),
        ("FCOS vs Dino U-Net", det[25:36] + det[-4:]),
        ("Cross dataset", det[36:]),
    ]:
        add(
            name,
            "Compare within family and training size only   /   Locked FP separate from ranked FROC",
            rows,
            cols,
        )
    add(
        "Localization",
        "Paired RGB folder gaps in percentage points   /   See source for simultaneous intervals",
        [r for r in data("statistical_evidence") if "rgb_holdout" in r["sample"]],
    )
    add(
        "Multi-view",
        "Real AOS   /   Same reference scenes, different numbers of views",
        native("mr28_view_count"),
    )
    add(
        "Multimodal",
        "Raw and integral have different support   /   Contrast only within dataset",
        [r for r in native("mr07_fusion_benchmark") if r["pair_id"] == "het_lora_pseudo"],
        "pair_label dataset method AP25 AP50 AP75 loso_R25 loso_FP25 FROC25_0425 FROC50_0425",
    )
    add(
        "Fusion order",
        "Real AOS   /   LOSO macro recall, pooled FROC at 0.425",
        native("mr28_pipeline_comparison"),
        "pipeline_label AP25 AP50 AP75 LOSO_R25 LOSO_R50 LOSO_FP25 FROC25_0425 FROC50_0425 empty_FP_at_sel_thr",
    )
    add(
        "AOS methods",
        "Real thermal   /   Contrast within budget only",
        native("aos_real_approaches"),
        "model approach fp_budget loso_R25 loso_FP25 loso_R50 pooled_AP25 pooled_FROC25_0425",
    )
    add(
        "Simulation",
        "Synthetic only   /   20–85% nominal occlusion",
        native("mr29_final_candidate"),
        "display_name domain n_gt AP25 AP50 AP75 R25 FP25 FROC25_0425 FROC50_0425",
    )
    add(
        "Drone swarm",
        "Synthetic only   /   18 targets across six matched scenes",
        native("mr30_final_candidate"),
        "descriptive_name moving_R25 moving_FP25 moving_ghost_count moving_AP50 moving_FROC25 moving_tp moving_n_gt",
    )
    add(
        "Tracking",
        "Two simulated episodes   /   Observed and extrapolated tracks are separate",
        native("mr30_temporal"),
    )
    add(
        "Small targets",
        "Synthetic conditions   /   Compare only within regime",
        native("mr29_sahi"),
        "arm_name regime n_gt R25 FP25 AP50 FROC25_0425 ms_per_view_est",
    )
    add(
        "Geometry",
        "O6 only   /   One flight, five references, locked threshold",
        [r for r in native("mr27b_altitude") if r["domain"].startswith("Real")],
        "method parameter value unit R25 FP25 AP50 FROC25_0425",
    )
    add(
        "Visibility and pose",
        "Historic report strata   /   RGB columns YOLO, frozen, LoRA. Thermal frozen, LoRA.",
        [
            r
            for r in data("visibility_pose_altitude")
            if r["result_id"].endswith(tuple(str(i) for i in range(10))) and ".md#" in r["result_id"]
        ],
        "subset conditions result_id",
    )
    add(
        "Cross transfer",
        "Phase 15   /   Published historical results only, no protected partitions reopened",
        native("phase15_cross"),
        "model dataset target_evaluation_images AP50 recall false_positives_per_image comparison_role",
    )
    add(
        "Negative results",
        "Trade-offs, blocked arms and scope decisions",
        data("negative_results"),
        "method objective benchmark baseline result interpretation status relevance evidence",
    )
    add(
        "WandB audit",
        "Historical catalog before MR-13   /   Role and service state are separate",
        data("wandb_reconciliation"),
        "run_id name role state created legacy_primary registry completed_registry summary_keys",
    )
    add(
        "Discrepancies",
        "Interpretation corrections   /   Original records preserved",
        data("metric_discrepancies"),
    )
    add(
        "Statistics",
        "Cluster units vary by study   /   Percentages and fractions have explicit units",
        data("statistical_evidence"),
    )
    add(
        "Candidates",
        "Review only   /   Different evidence domains   /   Blank means unavailable",
        data("final_candidate_matrix"),
    )
    add(
        "Paper evidence",
        "Project adaptations and validation limits   /   No novelty claim",
        data("paper_evidence"),
    )
    add(
        "Timeline",
        "Git dates   /   Research activity may precede the initial commit",
        data("research_timeline"),
    )
    Path("tables.json").write_text(json.dumps(tabs, allow_nan=False))
    print(len(tabs), sum(len(t["rows"]) for t in tabs))


def preserve(dest):
    dest = Path(dest)
    final = dest
    assert not dest.exists()
    dest = Path("verified-draft.xlsx")
    tables = json.loads(Path("tables.json").read_text())
    old = zipfile.ZipFile(os.environ["MR13_HISTORY"])
    new = zipfile.ZipFile("candidate.xlsx")
    added = {}
    ids = range(82, 82 + len(tables))
    for name, child in [
        ("xl/workbook.xml", "sheets"),
        ("xl/_rels/workbook.xml.rels", None),
        ("[Content_Types].xml", None),
        ("xl/styles.xml", "styles"),
    ]:
        a, b = [ET.fromstring(z.read(name)) for z in [old, new]]
        if child == "styles":
            offsets = {k: len(a.find("{*}" + k)) for k in ["fonts", "fills", "cellXfs", "borders"]}
            for k in offsets:
                orig = a.find("{*}" + k)
                src = b.find("{*}" + k)
                if k == "cellXfs":
                    for xf in src:
                        for key in ("font", "fill", "border"):
                            xf.set(key + "Id", str(int(xf.get(key + "Id", 0)) + offsets[key + "s"]))
                        if xf.get("numFmtId") == "200":
                            xf.set("numFmtId", "165")
                orig.extend(src)
                orig.set("count", str(len(orig)))
        else:
            parent = a.find("{*}sheets") if child == "sheets" else a
            for i, t in zip(ids, tables):
                el = copy.deepcopy(parent[-1])
                rel = f"MR13Sheet{i}"
                if child == "sheets":
                    el.set("sheetId", str(i))
                    el.set("name", "13 " + t["name"])
                    el.set("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", rel)
                elif name.endswith(".rels"):
                    el.set("Target", f"/xl/worksheets/sheet{i}.xml")
                    el.set("Id", rel)
                else:
                    el.set("PartName", f"/xl/worksheets/sheet{i}.xml")
                parent.append(el)
        added[name] = ET.tostring(a, encoding="utf-8")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name in old.namelist():
            out.writestr(name, added.get(name, old.read(name)))
        for i, t in zip(ids, tables):
            name = f"xl/worksheets/sheet{i}.xml"
            root = ET.fromstring(new.read(f"xl/worksheets/sheet{i-81}.xml"))
            sd = root.find("{*}sheetData")
            for node in root.iter():
                field = "style" if node.tag.endswith("}col") else "s"
                if field in node.attrib:
                    node.set(field, str(int(node.get(field)) + offsets["cellXfs"]))
            filt = ET.Element(
                root.tag.split("}")[0] + "}autoFilter",
                ref="A3:" + get_column_letter(len(t["headers"])) + str(len(t["rows"]) + 3),
            )
            root.insert(list(root).index(sd) + 1, filt)
            out.writestr(name, ET.tostring(root, encoding="utf-8"))
    with zipfile.ZipFile(dest) as z:
        assert all(z.read(p) == old.read(p) for p in old.namelist() if p.startswith("xl/worksheets/"))
    a = openpyxl.load_workbook(os.environ["MR13_HISTORY"], read_only=True)
    b = openpyxl.load_workbook(dest, read_only=True)
    assert b.sheetnames[:81] == a.sheetnames and len(b.sheetnames) == 81 + len(tables)
    count = 0
    for t, sh in zip(tables, b.worksheets[81:]):
        rows = list(sh.values)
        assert len(rows) == len(t["rows"]) + 3 and sh.title == "13 " + t["name"]
        for x, y in zip(t["rows"], rows[3:]):
            for j, v in enumerate(x):
                actual = y[j] if j < len(y) else None
                if hasattr(actual, "isoformat"):
                    actual = actual.isoformat() + ("Z" if "T" in str(v) else "")
                assert v == actual or isinstance(v, float) and math.isclose(v, actual, abs_tol=1e-12), (
                    sh.title,
                    j,
                    v,
                    actual,
                )
                count += 1
    with final.open("xb") as f:
        f.write(dest.read_bytes())
    print(len(b.sheetnames), count, "new data cells checked")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare()
    else:
        preserve(sys.argv[1])
