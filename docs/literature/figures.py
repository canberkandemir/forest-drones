"""Render local literature summaries from the checked inventory."""

from collections import Counter
from pathlib import Path
import argparse
import csv

import matplotlib.pyplot as plt


def render(rows, labels, groups, filename, title, caption):
    fig, ax = plt.subplots(figsize=(11, 2.1 + 0.38 * len(labels)))
    left = [0] * len(labels)
    for group, color in zip(groups, ["#183857", "#008578", "#DF853B"]):
        values = [sum(row["kind"] == group and key == label for row, key in rows) for label in labels]
        ax.barh(labels, values, left=left, color=color, height=0.65, label=group)
        left = [a + b for a, b in zip(left, values)]
    for i, count in enumerate(left):
        ax.text(count + max(left) * 0.015, i, str(count), va="center", color="#183857", weight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xticks([])
    fig.subplots_adjust(
        left=0.32, right=0.97, top=1 - 0.99 / fig.get_figheight(), bottom=0.64 / fig.get_figheight()
    )
    fig.suptitle(
        title,
        x=0.03,
        y=1 - 0.16 / fig.get_figheight(),
        ha="left",
        fontsize=17,
        weight="bold",
        color="#183857",
    )
    fig.legend(
        loc="upper left", bbox_to_anchor=(0.021, 1 - 0.49 / fig.get_figheight()), frameon=False, ncol=3
    )
    fig.text(0.03, 0.24 / fig.get_figheight(), caption, fontsize=10, color="#41546A")
    for ext in ["svg", "png"]:
        fig.savefig(filename.with_suffix("." + ext), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    with Path(__file__).with_name("literature_inventory.csv").open(encoding="utf8") as file:
        inventory = list(csv.DictReader(file))
    for field, title in [
        ("category", "Sources by research topic"),
        ("usage", "How sources relate to the research"),
    ]:
        rows = [
            (
                r,
                r[field]
                .split(" | ")[0]
                .replace("Implemented with project-specific adaptation", "Adapted implementation"),
            )
            for r in inventory
        ]
        labels = [k for k, _ in Counter(k for _, k in rows).most_common()]
        render(
            rows,
            labels,
            ["Academic", "Dataset", "Technical"],
            out / field,
            title,
            f"LogXY   /   Stage 10.1     •     {len(rows)} distinct records     •     One primary {field} per record. Counts describe references, not trials.",
        )
