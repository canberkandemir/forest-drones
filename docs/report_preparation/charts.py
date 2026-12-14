"""Generate two aggregate-only figures from archived values. No predictions are loaded."""

from pathlib import Path
import argparse, csv, json
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2] / "docs/benchmarks"


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "LogXY"})
    data = json.loads((root / "phase11_pose_season_visibility_20261119.json").read_text())["rgb_holdout1200"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.9))
    for ax, group in zip(axs, ["pose", "visibility"]):
        vals = data["recall_by_" + group]
        assert sum(v["gt"] for v in vals.values()) == 1461
        mat = [[v[m] for m in ["yolo11s", "frozen_mvr", "lora_mvr"]] for v in vals.values()]
        ax.imshow(mat, cmap="Blues", vmin=0.5, vmax=1, aspect="auto")
        ax.set_xticks(range(3), ["YOLO11s", "Frozen", "LoRA"])
        ax.set_yticks(
            range(len(vals)),
            [f"{k.title()}{'%' if group=='visibility' else ''}  ({v['gt']})" for k, v in vals.items()],
        )
        ax.set_title(group.title() + "  (annotations)", loc="left", pad=10)
        for i, row in enumerate(mat):
            for j, f in enumerate(row):
                ax.text(j, i, f"{f:.3f}", ha="center", va="center", color="white" if f > 0.78 else "#142C45")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.subplots_adjust(left=0.14, right=0.98, wspace=0.32, bottom=0.22, top=0.75)
    save(
        fig,
        out / "rgb_strata",
        "RGB recall by pose and visibility",
        "ForestPersons holdout1200  •  Fixed thresholds, previously examined groups. Color range 0.50–1.00.",
    )
    with next(root.glob("mr30_*/mr30_temporal_tracking_analysis.csv")).open() as f:
        rows = [r for r in csv.DictReader(f) if r["obs_IDF1"] and r["obs_HOTA"]]
    assert len(rows) == 5 and "Kalman" in rows[2]["method_label"]
    fig, ax = plt.subplots(figsize=(10, 4.9))
    for metric, delta, color in [("IDF1", -0.12, "#075985"), ("HOTA", 0.12, "#CC6600")]:
        vals = [float(x["obs_" + metric]) for x in rows]
        ax.scatter(vals, [i + delta for i in range(5)], color=color, label=metric, s=56)
        for i, x in enumerate(vals):
            ax.text(x + 0.023, i + delta, f"{x:.3f}", va="center", color=color, fontsize=9)
    ax.set_yticks(
        range(5),
        [
            "Sequential, no tracker",
            "Synchronized, no tracker",
            "Thermal + Kalman",
            "Rescue + ByteTrack variant",
            "Single + ByteTrack variant",
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE6EE")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    fig.subplots_adjust(left=0.29, right=0.96, bottom=0.21, top=0.79)
    save(
        fig,
        out / "tracking",
        "Observed tracking in simulated sequences",
        "Two 10-frame episodes  •  Input streams differ. HOTA uses one overlap threshold. Extrapolations excluded.",
    )


def save(fig, path, title, caption):
    fig.text(0.035, 0.91, title, weight="bold", size=17, color="#163248")
    fig.text(0.035, 0.055, caption, color="#344B60")
    for ext in ["png", "svg"]:
        fig.savefig(path.with_suffix("." + ext), dpi=180, metadata={"Date": None} if ext == "svg" else {})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
