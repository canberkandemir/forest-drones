"""Inventory only the reviewed exhibit names. New inputs require another rights review."""

import csv, json
from collections import Counter
from graphics import A, DOC, ROOT, charts, diagrams, sha, save

record = "https://doi.org/10.5281/zenodo.4024677"
o3 = "TRAIN_O3_00_20200122_145952"
views = "O3/RGB_rect/DSC04234.JPG, DSC04239.JPG, DSC04244.JPG"
o2 = "TRAIN_O2_00_20200108_151851"
world = "mv12_M01_seq + mv12_M16_sync"
credit = "David C. Schedl, Indrajit Kurmi and Oliver Bimber (2020) + LogXY"
catalog = {
    "rgb/detectors": ("ForestPersons", "mr24_sar_all_families_2026-12-12.csv", "MR24"),
    "rgb/pose": (
        "ForestPersons",
        "phase11_pose_season_visibility_20261119.json",
        "Phase 11",
    ),
    "thermal/detectors": (
        "ForestPersonsIR",
        "mr24_sar_all_families_2026-12-12.csv",
        "MR24",
    ),
    "benchmarks/belongings": (
        "ForestBelongings",
        "phase10b_forestbelongings_evaluation_20261118.json",
        "Phase 10B",
    ),
    "benchmarks/depth": ("AOS", "mr27b_altitude_depth_robustness.csv", "MR27B"),
    "aos/geometry": ("AOS", "mr28_unimodal_baselines.csv", "MR28"),
    "fusion/tradeoffs": ("AOS", "mr28_pipeline_comparison.csv", "MR28"),
    "simulation/tiles": ("Synthetic forest", "mr29_sahi_high_altitude.csv", "MR29"),
    "simulation/synchronization": (
        "Synthetic forest",
        "mr30_final_candidate_comparison.csv",
        "MR30",
    ),
}
catalog["rgb/visibility"] = catalog["rgb/pose"]
catalog["thermal/overlap"] = catalog["thermal/detectors"]


def inventory():
    rows = []

    def add(name, dataset, source, exp, kind, changes, ids=""):
        p = A / name
        real = record in source
        rows.append(
            dict(
                filename=name,
                dataset=dataset,
                source=source,
                image_id=ids or "none",
                status=kind,
                attribution=credit if real else "LogXY",
                rights=(
                    "CC BY 4.0 verified for AOS frames and labels"
                    if real
                    else "Original project graphics, no source photos"
                ),
                modifications=changes,
                experiment=exp,
                sha256=sha(p),
                bytes=p.stat().st_size,
                public="yes",
            )
        )

    for name, _ in [*charts(), *diagrams()]:
        data, file, exp = catalog.get(
            name, ("System", "final_pipeline_profiles.csv", "Stage 9")
        )
        src = next((ROOT / "docs/benchmarks").rglob(file)).relative_to(ROOT).as_posix()
        for ext in (".png", ".svg"):
            add(
                name + ext,
                data,
                src,
                exp,
                "diagram" if exp == "Stage 9" else "aggregate",
                "Vector layout or raster rendering",
            )
    for name, ids, exp in [
        ("hero/canopy.jpg", views.split(",")[0] + " + " + o2 + " + " + o3, "MR25 MR28"),
        ("aos/observations.jpg", o3, "MR18C MR28"),
        ("fusion/boxes.jpg", o3, "MR28"),
        ("animations/geometry.gif", o2 + " + O2/20200108_152947.tiff", "MR25"),
        ("animations/fusion.gif", o3, "MR18C MR28"),
        ("animations/reveal.gif", views + " + " + o3, "MR18C MR28"),
        ("video_previews/overview.png", views, "O3 views"),
        (
            "video_previews/overview.mp4",
            views + " + " + o3 + " + " + o2 + " + " + world,
            "Phase 10B/11 MR18C MR24 MR25 MR28 MR30",
        ),
    ]:
        mixed = name.endswith("mp4")
        add(
            name,
            "AOS + ETRI aggregates + simulator" if mixed else "AOS",
            record + " RAW_lowresRGB + archived panels per ASSET_ATTRIBUTION.md",
            exp,
            "real and synthetic" if mixed else "real",
            "Crop, resize and caption. Project overlays and registration where shown",
            ids,
        )
    for name in ["simulation/ghosts.jpg", "animations/swarm.gif"]:
        add(
            name,
            "Synthetic forest",
            "02_sequential_vs_synchronized_and_ghosts.png",
            "MR30",
            "synthetic",
            "Crop, resize, caption and compare",
            world,
        )
    for name in ["rgb", "thermal"]:
        add(
            "animations/" + name + ".gif",
            catalog[name + "/detectors"][0],
            ", ".join(
                sorted({v[1] for k, v in catalog.items() if k.startswith(name + "/")})
            ),
            "MR24 + " + ("Phase 11" if name == "rgb" else "Stage 9"),
            "aggregate",
            "Captioned chart sequence",
        )
    paths = {
        p.relative_to(A).as_posix()
        for p in A.rglob("*")
        if p.is_file() and p.name != ".DS_Store"
    }
    assert paths == {r["filename"] for r in rows}
    return sorted(rows, key=lambda x: x["filename"])


def summary(rows):
    return dict(
        stage="10.3",
        media_files=len(rows),
        formats=dict(Counter(r["filename"].split(".")[-1] for r in rows)),
        media_bytes=sum(r["bytes"] for r in rows),
        charts=11,
        diagrams=7,
        overview_seconds=72,
        public_gifs=6,
        local_only_gifs=2,
        profiles=30,
        routes=20,
        checkpoints=11,
        workbook_sheets=116,
        training=False,
        inference=False,
        protected_test=False,
        next_stage="10.4",
    )


if __name__ == "__main__":
    rows = inventory()
    with (DOC / "asset_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    save(DOC / "showcase_summary.json", json.dumps(summary(rows), indent=2) + "\n")
