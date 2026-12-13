"""Vector and 240 dpi aggregate figures. Run from repository root with a new output directory."""

import sys, re
from pathlib import Path
from collections import Counter
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from consolidate import B, OUT, read


def native(key):
    return read(next(B.rglob(key + "*.csv")))


def metrics(rows, k):
    return [float(r[k]) for r in rows]


def pick(rows, *indexes):
    return [rows[i - 2] for i in indexes]


navy, sea, rust, blue = "#14344b", "#087967", "#b24b2d", "#3467a0"
palette = [navy, sea, blue, rust]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#cbd7db",
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "svg.fonttype": "none",
        "axes.labelcolor": navy,
    }
)


def layout(title, sub):
    global fig, axes
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.1))
    fig.subplots_adjust(left=0.066, right=0.978, bottom=0.22, top=0.70, wspace=0.31)
    fig.text(0.045, 0.908, title, fontsize=19, weight="bold")
    fig.text(0.045, 0.824, sub, color=sea, fontsize=11)
    for a in axes:
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dfe7ea", lw=0.8)
        a.tick_params(length=0, pad=7)


def bars(i, title, labels, values, limit=1):
    a = axes[i]
    a.set_title(title, loc="left", weight="bold", pad=12, fontsize=11)
    a.bar(range(len(labels)), values, width=0.61, color=palette[: len(values)])
    a.set_xticks(range(len(labels)), labels, fontsize=9)
    a.set_ylim(0, limit * 1.14)
    for j, y in enumerate(values):
        a.text(j, y + limit * 0.027, f"{y:.3f}", ha="center", fontsize=9)


def save(key, note):
    fig.text(0.045, 0.052, "LOGXY    /    MR-13       " + note, fontsize=9, color="#446277")
    for ext in ["png", "svg"]:
        fig.savefig(dest / (key + "." + ext), dpi=240)
    plt.close(fig)


def plot():
    det = native("mr24_sar_all")
    rgb = det[:3]
    mv = native("mr28_pipeline_comparison")
    sim = native("mr29_final_candidate")
    swarm = native("mr30_final_candidate")
    layout(
        "RGB detection  /  Localization separates the systems",
        "ForestPersons holdout1200    •    1,461 annotations, 50 folders    •    train5000    •    MR-24",
    )
    labels = ["YOLO11s", "Frozen\nFCOS", "LoRA\nFCOS"]
    for i, m in enumerate(["AP50", "AP75", "R50"]):
        bars(i, ["A    AP50", "B    AP75", "C    Locked Recall50"][i], labels, metrics(rgb, m))
    save(
        "01_rgb",
        "Previously exposed image-disjoint sample. Different training recipes. Locked FP50 per image in bar order    0.337  /  0.375  /  0.393",
    )
    layout(
        "Thermal detection  /  The operating point matters",
        "ForestPersonsIR val600    •    A and B use 1,000 training images    •    C contrasts supervision regimes    •    MR-24",
    )
    ir = pick(det, 29, 27, 28)
    bars(0, "A    AP50", labels, metrics(ir, "AP50"))
    bars(1, "B    Actual FP50 per image", labels, metrics(ir, "FP50_img"), 0.55)
    axes[1].axhline(0.425, ls="--", color=rust)
    bars(
        2,
        "C    AP50 by head and mask type",
        ["Frozen\nFCOS", "Dino U-Net\nbox", "Dino U-Net\npseudo"],
        metrics(pick(det, 27, 36, 37), "AP50"),
    )
    save(
        "02_thermal",
        "Dashed line marks the calibration target. Panel C uses calibrated 16C.7 decoders. No architecture-only inference.",
    )
    layout(
        "Recall and false positives  /  Ranked versus locked",
        "ForestPersons RGB holdout1200    •    50 folders    •    Phase 16C.1 ranked points and MR-24 operating points",
    )
    curves = native("froc_curve_data")
    for i, model in enumerate(["yolo11s", "frozen_mvr", "lora_mvr"]):
        for j, iou in enumerate(["0.5", "0.75"]):
            rows = [r for r in curves if r["model"] == model and r["iou"] == iou]
            axes[j].plot(
                metrics(rows, "budget"),
                metrics(rows, "recall"),
                color=palette[i],
                marker=".",
                label=labels[i].replace("\n", " "),
            )
        axes[2].scatter(float(rgb[i]["FP50_img"]), float(rgb[i]["R50"]), color=palette[i], s=75)
    for a, t in zip(axes, ["A    FROC50", "B    FROC75", "C    Locked Recall50"]):
        a.set_title(t, loc="left", weight="bold", fontsize=11)
        a.axvline(0.425, color=rust, ls="--")
        a.set_ylim(0, 1)
        a.set_xlim(0, 0.46)
        a.set_xlabel("FP budget / image" if a != axes[2] else "Actual FP / image")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    save(
        "03_froc",
        "The dashed line is 0.425 FP/image. Curves connect available sampled budgets. The markers in C use frozen thresholds.",
    )
    layout(
        "Real aerial observations  /  Fusion order changes the outcome",
        "AOS 4024677    •    Six positive scenes, 192 repeated annotations    •    16 calibrated views for multi-view pipelines    •    MR-28",
    )
    arms = pick(mv, 3, 6, 13, 8)
    names = ["Single\nthermal", "Thermal\nconsensus", "RGB\nrescue", "Refine\nfirst"]
    for i, k in enumerate(["LOSO_R25", "AP50", "LOSO_FP25"]):
        bars(
            i,
            ["A    Scene-average Recall25", "B    Pooled AP50", "C    Actual FP25 per reference"][i],
            names,
            metrics(arms, k),
            0.55 if i == 2 else 1,
        )
    axes[2].axhline(0.425, color=rust, ls="--")
    save(
        "04_fusion",
        "Rescue adds an RGB integral after thermal consensus. Refinement uses paired RGB before consensus and exceeds the FP target.",
    )
    layout(
        "Where the evidence comes from",
        "Separate protocols in each panel    •    Compare methods within panels only    •    Ranked Recall25 at 0.425 FP/image",
    )
    pairs = native("mr28_model_pair")
    bars(
        0,
        "A    Real AOS thermal multi-view",
        ["YOLO11s", "Frozen\nFCOS", "LoRA\nFCOS", "Dino U-Net\npseudo"],
        metrics(pick(pairs, 2, 3, 4, 7), "mv_thermal_FROC25_0425"),
    )
    bars(
        1,
        "B    Real AOS combined fusion",
        ["Thermal", "Rescue", "WBF", "Refine\nfirst"],
        metrics(pick(mv, 6, 13, 12, 8), "FROC25_0425"),
    )
    bars(
        2,
        "C    Simulated 20–85% occlusion",
        ["Thermal", "Rescue", "WBF", "Refine\nfirst"],
        metrics(pick(sim, 6, 8, 9, 10), "FROC25_0425"),
    )
    save(
        "05_domains",
        "A–B    MR-28, six positive scenes.     C    MR-29, 15 simulated positive scenes. No pooled real–simulated score.",
    )
    layout(
        "Visibility and pose  /  Stratified evidence",
        "A and B    ForestPersons RGB holdout1200, YOLO11s    •    C    Synthetic thermal consensus, three worlds per setting",
    )
    report = next(Path("docs/reports").glob("phase11*md")).read_text()

    def strata(keys):
        return [float(re.search(r"^\| " + k + r" \| [\d,]+ \| ([\d.]+)", report, re.M)[1]) for k in keys]

    bars(
        0, "A    Reported recall by visibility", ["20", "40", "70", "100"], strata(["20", "40", "70", "100"])
    )
    bars(
        1,
        "B    Reported recall by pose",
        ["Lying", "Sitting", "Standing"],
        strata(["lying", "sitting", "standing"]),
    )
    alt = [r for r in native("mr29_altitude") if r["system"].startswith("D_") and r["sweep"] == "altitude"]
    bars(
        2,
        "C    Recall25 by altitude",
        [str(int(float(r["altitude_m"]))) + " m" for r in alt],
        metrics(alt, "R25"),
    )
    save(
        "06_strata",
        "Phase 11 labels are preserved. Visibility categories are not the simulator’s nominal occlusion settings. Panel C uses a fixed FoV.",
    )
    layout(
        "Canopy and motion  /  Synthetic stress tests",
        "A    Volumetric forest, thermal consensus    •    B and C    Six matched moving worlds at 1.2 m/s, 18 targets",
    )
    occ = [r for r in native("mr29_occlusion") if r["system"].startswith("D_")]
    a = axes[0]
    a.plot([100 * v for v in metrics(occ, "occ_nominal")], metrics(occ, "R25"), color=sea, marker="o")
    a.set_title("A    Locked Recall25", loc="left", fontsize=11, weight="bold")
    a.set_xlabel("Nominal occlusion (%)")
    a.set_ylim(0, 1.08)
    for i, k in enumerate(["moving_R25", "moving_FP25"]):
        bars(
            i + 1,
            ["B    Locked Recall25", "C    Actual FP25 per image"][i],
            ["Sequential", "Sync", "Sync\nWBF", "Sync\nrefine"],
            metrics(pick(swarm, 4, 5, 8, 9), k),
            4 if i else 1,
        )
    save(
        "07_motion",
        "MR-29 and MR-30 use the internal simulator. Sequential scanning produced 21 ghosts. No official swarm archive or real motion labels.",
    )
    layout(
        "Failure analysis  /  Calibration, fusion and contrast",
        "A and B    Real O6 validation, five references    •    C    Real raw AOS, heterogeneous pair    •    Different denominators",
    )
    geo = [r for r in native("mr27b_altitude") if r["domain"].startswith("Real")]
    bars(
        0,
        "A    Thermal Recall25 vs depth",
        ["−10%", "Nominal", "+10%"],
        metrics(
            [
                next(
                    r
                    for r in geo
                    if r["method"] == "Thermal geometric consensus"
                    and r["value"] == k
                    and r["parameter"] in ("nominal", "altitude_pct")
                )
                for k in ["-10", "0", "10"]
            ],
            "R25",
        ),
    )
    bars(
        1,
        "B    RGB refinement AP50",
        ["Nominal", "Sparse\nplane"],
        metrics(
            [
                r
                for r in geo
                if r["method"].startswith("RGB localization") and r["parameter"] in ("nominal", "sparse")
            ],
            "AP50",
        ),
    )
    bars(
        2,
        "C    Fusion FROC25 at 0.425",
        ["Thermal", "Strict\nIoU", "RGB\nprimary", "Rescue"],
        metrics(pick(native("mr07_fusion_benchmark"), 207, 209, 214, 219), "FROC25_0425"),
    )
    save(
        "08_geometry",
        "MR-27B uses software perturbations. MR-07 uses raw single views. No physical camera compatibility claim.",
    )
    layout(
        "Research chronology  /  Activity and supporting records",
        "October – December 2026    •    Commit dates, run start dates and evidence roles    •    Descriptive counts only",
    )
    for i, (name, col) in enumerate([("research_timeline", "date"), ("wandb_reconciliation", "created")]):
        counts = Counter(r[col][:7] for r in read(OUT / f"mr13_{name}.csv"))
        v = [counts[f"2026-{m}"] for m in range(10, 13)]
        bars(i, ["A    Repository commits", "B    Recorded W&B runs"][i], ["Oct", "Nov", "Dec"], v, max(v))
    runs = read(OUT / "mr13_wandb_reconciliation.csv")
    v = Counter(r["state"] for r in runs)
    bars(
        2,
        "C    Non-finished service states",
        ["Failed", "Killed", "Crashed"],
        [v[x] for x in ("failed", "killed", "crashed")],
        max(v["failed"], v["killed"], v["crashed"]),
    )
    save(
        "09_timeline",
        "Git dates start after the first reports. No October tracking record in this W&B project. December ends at the MR-13 snapshot.",
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=False)
    plot()
