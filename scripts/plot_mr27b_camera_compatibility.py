"""Reproduce the local MR-27B charts from aggregate CSV exports only."""

import argparse, csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scripts.run_mr27b_camera_compatibility import REAL, SIM, T, R, B, C, D, E

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/benchmarks/mr27b_camera_compatibility_20261213"
blue, teal, orange, purple, ink = "#215DB0", "#007C73", "#C44F1D", "#7151AC", "#142F48"
styles = {
    B: ("Thermal consensus", blue),
    C: ("RGB rescue", teal),
    D: ("Localization first", orange),
    E: ("Tiled thermal", purple),
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#A6B6C7",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titleweight": "bold",
        "svg.fonttype": "none",
        "svg.hashsalt": "camera27",
    }
)


def rows(name):
    with (TABLES / f"mr27b_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def chart(out, n, name, title, subtitle, panels, legend=True):
    fig, axes = plt.subplots(1, len(panels), figsize=(13.6, 5.7))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.75, bottom=0.22, wspace=0.31)
    fig.text(0.055, 0.91, title, size=19, weight="bold")
    fig.text(0.055, 0.835, subtitle, size=11, color="#485F74")
    for ax, fn in zip(np.atleast_1d(axes), panels):
        fn(ax)
    if legend:
        h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=False)
    fig.savefig(out / f"{n:02d}_{name}.png", dpi=150)
    plt.close(fig)


def lines(name, domain, param, label, metric="AP50"):
    def panel(ax):
        for method, (desc, color) in styles.items():
            rr = [
                r
                for r in rows(name)
                if r["domain"] == domain and r["method"] == method and r["parameter"] in ("nominal", param)
            ]
            if not rr:
                continue
            rr.sort(key=lambda r: float(r["value"]))
            ax.plot(
                [float(r["value"]) for r in rr],
                [float(r[metric]) for r in rr],
                color=color,
                lw=2,
                marker="o",
                label=desc,
                alpha=0.88,
            )
        ax.set_title(domain + "  ·  " + metric.replace("FROC25_0425", "FROC25"))
        ax.set_xlabel(label)
        ax.set_ylim(-0.04, 1.05)
        ax.grid(axis="y", alpha=0.24)

    return panel


def diagram(out, n, title, subtitle, levels):
    fig, ax = plt.subplots(figsize=(14, 2 + 1.48 * len(levels)))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.04, top=1 - 1.25 / fig.get_figheight())
    ax.set(xlim=(0, 1), ylim=(0, len(levels)))
    ax.axis("off")
    fig.text(0.04, 1 - 0.49 / fig.get_figheight(), title, size=20, weight="bold")
    fig.text(0.04, 1 - 0.88 / fig.get_figheight(), subtitle, size=11, color="#486078")
    for i, level in enumerate(levels):
        y = len(levels) - i - 0.5
        for j, (head, body) in enumerate(level):
            w = 1 / len(level)
            x = (j + 0.5) * w
            color = [blue, teal, purple][j % 3]
            ax.add_patch(
                FancyBboxPatch(
                    (x - w * 0.48, y - 0.36),
                    0.96 * w,
                    0.72,
                    boxstyle="round,pad=0.003,rounding_size=0.015",
                    facecolor="#F1F6FA",
                    edgecolor=color,
                    lw=1.35,
                )
            )
            ax.text(x, y + 0.155, head, ha="center", va="center", size=12, color=color, weight="bold")
            ax.text(x, y - 0.103, body, ha="center", va="center", size=10, linespacing=1.4)
            if i:
                prev = len(levels[i - 1])
                origin = (j + 0.5) / prev if prev == len(level) else 0.5 if prev == 1 else x
                if len(level) == 1 and prev > 1:
                    origins = [(u + 0.5) / prev for u in range(prev)]
                else:
                    origins = [origin]
                for src in origins:
                    ax.annotate(
                        "",
                        xy=(x if len(level) > 1 else src, y + 0.365),
                        xytext=(x if prev == 1 else src, y + 0.64),
                        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#50677B"),
                    )
    fig.savefig(out / f"{n:02d}_diagram.png", dpi=150)
    if n == 11:
        fig.savefig(out / "mr27b_architecture.svg", metadata={"Date": None})
    plt.close(fig)


def effects(name, domain, variants, metric):
    def panel(ax):
        for i, (m, desc, c) in enumerate([(T, "Thermal Dino U-Net", blue), (R, "RGB LoRA FCOS", teal)]):
            vals = {
                r["variant"]: float(r[metric])
                for r in rows(name)
                if r["method"] == m and r["domain"] == domain
            }
            keys = [v for v in variants if v in vals]
            ax.bar(
                np.array([variants.index(k) for k in keys]) + (i - 0.5) * 0.36,
                [vals[k] for k in keys],
                width=0.35,
                color=c,
                label=desc,
            )
        ax.set_xticks(range(len(variants)), [v.replace("_", " ") for v in variants], rotation=18, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(domain + "  ·  " + metric)
        ax.grid(axis="y", alpha=0.2)

    return panel


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("*.png")):
        raise FileExistsError("Use a new figure directory")
    diagram(
        out,
        1,
        "Sensor inputs and detector compatibility",
        "Documentation and code review   /   L-BLAST color and monochrome are separate visible variants.",
        [
            [
                ("Visible color", "Decode RGB and verify bit packing"),
                ("Visible monochrome", "Single intensity channel"),
                ("Separate thermal sensor", "Require calibrated grayscale input"),
            ],
            [
                ("RGB preprocessing", "YOLO letterbox or 672 short side\nDINO patch grid in multiples of 16"),
                ("Compatibility probe only", "Replicate luma into three channels\nNo thermal information"),
                (
                    "Thermal preprocessing",
                    "Check dynamic range and normalize\n320 × 256 for the pseudo-mask head",
                ),
            ],
            [
                ("Visible detections", "YOLO11s or DINOv3 FCOS\nValidate precision on target imagery"),
                ("Abstain without validation", "No validated mono operating point"),
                ("Thermal detections", "FP32 pseudo-mask probabilities\nFCOS or SAAI alternatives"),
            ],
        ],
    )

    def sizes(ax):
        a = [r for r in rows("resolution_sensitivity") if r["method"] == T and r["domain"] == REAL]
        ax.barh(
            [r["variant"] for r in a],
            [float(r["median_short_edge_px"]) for r in a],
            color=[blue, teal, teal, teal, orange],
        )
        ax.set_xlabel("Median box short edge on canvas (px)")
        ax.set_title("Real O6 labels on transformed canvases")

    chart(
        out,
        2,
        "representation",
        "Canvas size changes box dimensions",
        "Input is 512 × 512. The 1920 × 1080 wide proxy stretches existing pixels and adds no optical detail.",
        [
            sizes,
            effects(
                "resolution_sensitivity",
                REAL,
                ["native", "half", "stretch", "letterbox", "wide_proxy"],
                "AP25",
            ),
        ],
    )
    diagram(
        out,
        3,
        "Camera coordinates and paired registration",
        "Geometric convention   /   Rectify each sensor before registering observations.",
        [
            [
                ("Optics", "K contains fx, fy, cx, cy\nRemove distortion before applying K"),
                ("Pose", "World to camera   Xc = R Xw + t\nWorld center   C = −Rᵀ t"),
            ],
            [
                (
                    "Common rectified pixel grid",
                    "For coincident centers, sample RGB at Kᵣ Rᵣ Rₜᵀ Kₜ⁻¹ uₜ. With a lever arm, account for depth.",
                )
            ],
            [
                (
                    "Source to reference",
                    "Invert the sampling map to project detections. Check validity and positive depth before consensus.",
                )
            ],
        ],
    )

    def ray(ax):
        for i, x in enumerate([0, 5]):
            ax.scatter(x, 0, c=ink)
            ax.text(x, 0.48, ["Reference", "Source"][i], ha="center")
            ax.plot([x, 2], [0, -6], color=blue, lw=2)
            ax.plot([x, x + (2 - x) * 0.7], [0, -4.2], color=orange, lw=2, ls="--")
        ax.axhline(-6, color=blue, label="Target plane")
        ax.axhline(-4.2, color=orange, label="Assumed plane")
        ax.scatter(2, -6, c=blue)
        ax.set(xlim=(-1, 6), ylim=(-7, 1.3))
        ax.axis("off")

    chart(
        out,
        4,
        "plane",
        "A wrong plane separates rays from the same person",
        "Illustrative geometry   /   Projected error grows with baseline and inverse-depth mismatch.",
        [ray],
    )
    for n, name, phrase, file, param, labels in [
        (
            5,
            "altitude",
            "Altitude proxy",
            "altitude_depth_robustness",
            "altitude_pct",
            ["Depth bias (%)"] * 2,
        ),
        (
            6,
            "focus",
            "Focal-plane error",
            "altitude_depth_robustness",
            "depth",
            ["Depth offset (COLMAP units)", "Depth offset (m)"],
        ),
        (
            7,
            "pose",
            "Camera rotation",
            "camera_pose_robustness",
            "rotation",
            ["Local angular noise σ (degrees)"] * 2,
        ),
        (
            8,
            "alignment",
            "Cross-modal registration",
            "cross_modal_alignment",
            "rgb_dx",
            ["RGB horizontal shift (px)"] * 2,
        ),
    ]:
        chart(
            out,
            n,
            name,
            phrase + " and localization",
            "Controlled perturbations   /   Five validation viewpoints and six simulated scenes. Tiled results are real-data only.",
            [lines(file, domain, param, l) for domain, l in zip([REAL, SIM], labels)],
        )

    def view(domain):
        def panel(ax):
            for policy, c in [
                ("index proximity", blue),
                ("baseline diverse", teal),
                ("geometry aware", orange),
            ]:
                rr = [
                    r
                    for r in rows("viewpoint_selection")
                    if r["domain"] == domain and r["parameter"] == policy and r["method"] == B
                ]
                ax.plot(
                    [int(r["value"]) for r in rr],
                    [float(r["FROC25_0425"]) for r in rr],
                    marker="o",
                    label=policy,
                    color=c,
                )
            ax.set(
                ylim=(0, 1),
                xticks=[1, 2, 4, 8, 12, 16],
                xlabel="Distinct views",
                title=domain + "  ·  FROC25",
            )
            ax.grid(axis="y", alpha=0.25)

        return panel

    chart(
        out,
        9,
        "views",
        "View count and geometric diversity",
        "Thermal consensus at 0.425 FP/image   /   Index proximity uses the existing aperture pool, not measured frame intervals.",
        [view(REAL), view(SIM)],
    )
    chart(
        out,
        10,
        "exposure",
        "Blur, brightness and contrast",
        "Software stress only   /   Horizontal averages of 5 or 15 px, gain ×0.6 or ×1.4, contrast ×0.5. Mono is RGB-only.",
        [
            effects(
                "motion_blur_exposure",
                dom,
                ["native", "blur5", "blur15", "dark", "bright", "contrast", "mono"],
                "AP25",
            )
            for dom in [REAL, SIM]
        ],
    )
    diagram(
        out,
        11,
        "Camera-compatible search pipeline",
        "Proposed software architecture   /   L-BLAST provides a visible input. Thermal and synchronized capture require independent verification.",
        [
            [
                (
                    "Visible input • optional",
                    "Color frames and exposure midpoint\nVerify decode and sensor mode",
                ),
                (
                    "Metadata • required for geometry",
                    "Intrinsics, distortion, poses, common clock\nScale, plane source and uncertainty",
                ),
                (
                    "Thermal input • separate",
                    "Thermal frames and exposure midpoint\nCheck clipping and contrast",
                ),
            ],
            [
                ("Visible detections", "Rectify → RGB grid → DINOv3 FCOS\nInvert resize and padding"),
                (
                    "Geometry and selection",
                    "Estimate plane → assess residuals\nSelect distinct views within time budget",
                ),
                (
                    "Thermal detections",
                    "Normalize → Dino U-Net FP32\nConditional 2 × 2 tiling for small targets",
                ),
            ],
            [
                (
                    "Quality gates and association",
                    "Require a usable sensor. Validate registration, motion span and independent view support before combining observations.",
                )
            ],
            [
                (
                    "Recall profile",
                    "Thermal geometric consensus → RGB rescue\nCheck weighted fusion in low contrast",
                ),
                (
                    "Localization profile",
                    "Refine with aligned RGB per view\nThen project and fuse thermal boxes",
                ),
                ("Fallback profile", "Missing RGB → thermal only\nUnreliable geometry → single frame"),
            ],
            [
                (
                    "Static or moving output",
                    "Static targets use diverse views. Moving targets require synchronized capture or short-window tracking.",
                )
            ],
            [
                (
                    "Search evidence and uncertainty",
                    "Return reference boxes, scores, time, track status and sensor provenance. Mark blind or unreliable regions as unknown.",
                )
            ],
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
