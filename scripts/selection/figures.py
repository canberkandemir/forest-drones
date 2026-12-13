"""Offline publication graphics from the frozen decision table."""

from pathlib import Path
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from build import read, BUDGET

base = Path(os.environ["FS"])
dest = Path(os.environ["PS9"]) / "figures"
dest.mkdir(exist_ok=True, parents=True)
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "selection",
        "font.family": "DejaVu Sans",
        "text.color": "#143653",
    }
)
navy, teal, rust = "#143653", "#00796E", "#AA491A"


def save(fig, key):
    for folder, ext in [(base, "svg"), (dest, "png")]:
        with (folder / (key + "." + ext)).open("xb") as f:
            fig.savefig(f, format=ext, dpi=155, metadata={"Date": None} if ext == "svg" else {})
    path = base / (key + ".svg")
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def flow(key, title, sub, lanes):
    lines = [x.split("|") for x in lanes]
    n = len(lines)
    fig = plt.figure(figsize=(13, 2.1 + n * 1.04))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 13), ylim=(-0.55, n + 1.45))
    ax.axis("off")
    ax.text(
        0.25,
        n + 1.12,
        "LOGXY    /    PROFILE SELECTION                                     RESEARCH USE ONLY",
        color=teal,
        weight="bold",
        size=10,
    )
    ax.text(0.25, n + 0.59, title, size=21, weight="bold")
    ax.text(0.25, n + 0.20, sub, size=11)
    for i, (label, *row) in enumerate(lines):
        assert len(row) == 3
        y = n - i - 0.49
        color = rust if label.startswith("!") else [teal, navy][i % 2]
        ax.text(0.25, y, label.lstrip("!"), color=color, weight="bold", size=11, va="center")
        for j, cell in enumerate(row):
            x = 2.3 + 3.6 * j
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - 0.35),
                    3.12,
                    0.70,
                    boxstyle="round,pad=0.01,rounding_size=0.07",
                    fc=color + "0E",
                    ec=color,
                    lw=1,
                )
            )
            t = ax.text(x + 1.56, y, cell.replace("/n", "\n"), ha="center", va="center", size=11)
            assert t.get_window_extent(fig.canvas.get_renderer()).width < 3.08 * fig.dpi, cell
            if j < 2:
                ax.annotate(
                    "", (x + 3.57, y), (x + 3.16, y), arrowprops=dict(arrowstyle="->", color=color, lw=1.6)
                )
    ax.text(
        0.25,
        -0.28,
        "Read each path from left to right.   •   Alternatives require separate calibration.   •   Unobserved regions remain unknown.",
        size=10,
        color=navy,
    )
    save(fig, key)


flow(
    "architecture",
    "Modular person detection and localization",
    "Acquisition supplies frames and metadata. Choose a compatible path using motion, geometry and sensor availability.",
    [
        "Visible|Acquire RGB + timestamp|Decode and resize/nOptional 2 × 2 SAHI|YOLO11s standalone/nLoRA FCOS for fusion",
        "Thermal|Acquire thermal + timestamp|Normalize and resize/nOptional 2 × 2 SAHI|FCOS or Dino U-Net/nFP32 maps and boxes",
        "Geometry|Intrinsics, poses, distortion/nClock and rig validation|Estimate plane and tilt/nCheck depth and parallax|Select diverse viewpoints/nCheck visibility",
        "Static recall|Thermal box projection|Geometric consensus/n+ matched RGB integral|RGB rescue or weighted/nbox fusion",
        "Static precision|Registered per-view pairs|RGB localization refinement|Geometric box consensus",
        "Motion|Synchronized views/nor short sequential prefix|Time-specific detections|Optional Kalman or/nByteTrack-style association",
        "!Fallback|Missing calibration|Single-view native boxes|Flag unreliable geometry",
        "Output|Boxes, scores, tracks|Coverage and uncertainty/ndiagnostics|Detection state, location/nand evidence provenance",
    ],
)
flow(
    "recall",
    "Maximum recall  /  static paired views",
    "Real AOS • Same 16-view aperture and focus plane for both streams.",
    [
        "Thermal|FP32 pseudo masks|Project and cluster|Thermal consensus scores",
        "Visible|Register RGB and refocus|LoRA FCOS on integral|RGB support scores",
        "Default|Fold-calibrated streams|Thermal-primary rescue|Recall25 0.9883/n0.3333 FP per image",
        "Alternative|Same inputs|Alignment-tolerant WBF|AP50 0.5847/n0.4000 FP per image",
    ],
)
flow(
    "localization",
    "Maximum localization  /  conditional",
    "Real AOS • Preserve thermal confidence while correcting spatial extent.",
    [
        "Pair|Registered frames|Pseudo mask boxes/n+ LoRA FCOS|Match within each view",
        "Refine|Thermal location weight 0.60|Project refined boxes|Consensus on target plane",
        "!Gate|AP50 0.9080|0.4667 FP per image/nexceeds 0.425|Independent calibration/nand validation required",
    ],
)
flow(
    "thermal",
    "Thermal-only routes",
    "Separate conventional imagery, real aperture imagery and diagnostic controls.",
    [
        "Single frame|ForestPersonsIR-like|LoRA FCOS 3000|Scored native boxes",
        "Aperture|Validated static geometry|FP32 masks and projection|Thermal consensus",
        "!No geometry|Thermal AOS frame|Single pseudo mask|Native coordinates only",
        "Diagnostic|Calibrated aperture|Continuous RX integration|Anomaly review",
    ],
)
flow(
    "rgb",
    "Visible-only routes",
    "Source-domain comparisons use frozen rules. Aerial optical sectioning requires independent validation.",
    [
        "Standalone|Decoded color image|YOLO11s at 640|Scored native boxes",
        "Optional|YOLO + legacy LoRA FCOS|Frozen support rule B|Extra recall at lower AP",
        "!AOS|Registered RGB integral|LoRA FCOS evidence|Review only without thermal",
    ],
)
flow(
    "moving",
    "Moving people  /  simulation only",
    "The synchronized comparison uses six matched synthetic worlds at 1.2 m/s.",
    [
        "Thermal|Same-time views|Thermal consensus|13 of 18 hits",
        "Paired|Same-time registered views|Weighted box fusion|14 of 18 hits",
        "Coordinates|Same-time pairs|Refine before consensus|AP50 0.7723",
        "!Sequential|Four-frame prefix|Short thermal consensus|Three straight scenes only",
        "Tracking|Ordered detections|Kalman on thermal or/nassociation on rescue|Observed identities",
    ],
)
flow(
    "routing",
    "Routing under uncertainty",
    "Check prerequisites before choosing an objective. A failed gate takes priority over a preferred profile.",
    [
        "!No signal|Absent or unusable data|Withhold predictions|Unobserved",
        "!Invalid plane|Uncertain depth or pose|Disable projection|Native observations only",
        "!Misalignment|Invalid registration|Exclude RGB contribution|Thermal if independently valid",
        "Motion|Check exposure timing|Synchronized or short|Track when supported",
        "Static|Check modality and scale|Full frame or validated tiles|Select recall or refinement",
        "!Poor coverage|Check occlusion and contrast|Flag blind or uncertain area|Review, never clear",
    ],
)

data = {r["id"]: r for r in read(base / "final_model_selection.csv")}
for key, title, ids, metric, cost in [
    (
        "aos_comparison",
        "Real AOS   /   six positive scene folds",
        "single geometry rescue weighted localize",
        "R25",
        "FP25",
    ),
    (
        "moving_comparison",
        "Simulated motion   /   six matched worlds at 1.2 m/s",
        "sequential sync sync_rescue sync_weighted sync_localize",
        "R25",
        "FP25",
    ),
    ("rgb_comparison", "ForestPersons RGB   /   holdout 1200", "rgb rgb_frozen rgb_lora", "R50", "FP50"),
    (
        "ir_comparison",
        "ForestPersonsIR   /   val600, 3000 training images",
        "thermal thermal_quiet",
        "R50",
        "FP50",
    ),
]:
    group = [data[x] for x in ids.split()]
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.1 + len(group) * 0.58))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.72, bottom=0.18, wspace=0.24)
    fig.text(0.025, 0.88, title, fontsize=18, weight="bold")
    for i, (ax, m, label) in enumerate(
        zip(
            axs,
            [metric, "AP50", cost],
            ["Recall at IoU " + metric[1:] + "%", "Ranked AP50", "Actual FP / image"],
        )
    ):
        vals = [float(x[m]) for x in group]
        ax.barh(
            range(len(vals)),
            vals,
            color=[rust if i == 2 and v > BUDGET else [teal, navy, teal][i] for v in vals],
            height=0.53,
        )
        span = max(0.52, max(vals)) if i == 2 else 1
        if i == 2:
            ax.axvline(BUDGET, color=rust, ls="--", lw=1.4)
        for j, v in enumerate(vals):
            offset = max(v, BUDGET) if i == 2 else v
            ax.text(offset + 0.035 * span, j, f"{v:.4f}", va="center", size=10)
        ax.set(
            yticks=range(len(vals)),
            yticklabels=[] if i else [x["method"] for x in group],
            xlim=(0, 1.4 * span),
            xticks=[0, span / 2, span],
        )
        ax.invert_yaxis()
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.set_title(label, loc="left", size=11, weight="bold")
    fig.text(
        0.025,
        0.04,
        "Dashed line marks the 0.425 budget.   •   Bars use observed thresholds for recall and false positives. AP uses ranked predictions.",
        size=10,
    )
    save(fig, key)
