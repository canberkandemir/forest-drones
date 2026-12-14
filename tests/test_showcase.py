"""Portable, offline checks for the handover gallery."""

import json, re, sys, shlex
from pathlib import Path
from xml.etree import ElementTree
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
DOC = BASE / "docs/showcase"
sys.path.insert(0, str(DOC))
try:
    import graphics as g
    import inventory
finally:
    sys.path.pop(0)
main = (BASE / "README.md").read_text()


def test_exhibits():
    rows = inventory.inventory()
    assert json.loads((DOC / "showcase_summary.json").read_text()) == inventory.summary(
        rows
    )
    assert len(rows) == 48
    assert g.read(DOC / "asset_manifest.csv") == [
        {k: str(v) for k, v in row.items()} for row in rows
    ]
    for row in rows:
        p = g.A / row["filename"]
        assert 0 < row["bytes"] < 2_000_000 and row["public"] == "yes"
        assert "TEST" not in row["image_id"]
        if row["status"].startswith("real"):
            assert "4024677" in row["source"] and "CC BY 4.0" in row["rights"]
        if p.suffix in {".png", ".jpg", ".gif"}:
            with Image.open(p) as im:
                assert not im.getexif()
                if p.suffix == ".gif":
                    assert im.n_frames == 3
                im.load()
        elif p.suffix == ".mp4":
            b = p.read_bytes()
            assert (
                b[4:8] == b"ftyp" and b.find(b"moov") < b.find(b"mdat") and b"avc1" in b
            )
        else:
            ElementTree.parse(p)
        assert b"/Users/" not in p.read_bytes()


def test_vectors():
    for path, svg in [*g.charts(), *g.diagrams()]:
        assert (g.A / (path + ".svg")).read_text().strip() == svg
        assert (g.A / (path + ".png")).exists()


def test_metrics():
    for table in g.tables():
        assert table in main and table in (DOC / "benchmark_results.md").read_text()
    raw = g.read(g.B / "mr24_sar_all_families_2026-12-12.csv")
    for r, threshold in zip(raw[28:30], (0.60, 0.58)):
        assert r["R25"] == r["R50"] == "0.998333"
        assert r["total_gt"] == "600" and float(r["locked_thr"]) == threshold
        assert r["FP25_img"] == r["FP50_img"]
    for s in [
        "0.467 FP/image",
        "0.425 FP/image",
        "599/600",
        "six historical rescue cutoffs",
        "Synthetic simulation only",
    ]:
        assert s in main


def test_navigation():
    for page in [BASE / "README.md", *DOC.glob("*.md")]:
        s = page.read_text()
        assert "/Users/" not in s
        for href in re.findall(r"\]\(([^)]+)\)", s):
            if href.startswith("https://"):
                continue
            rel, _, fragment = href.partition("#")
            target = (page.parent / rel).resolve() if rel else page
            assert target.exists() and target.is_relative_to(BASE), (page, href)
            if fragment:
                headings = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                assert fragment in [
                    re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                    for h in headings
                ], fragment


def test_profiles():
    zoo = (DOC / "model_zoo.md").read_text()
    for profile in g.read(g.F / "final_pipeline_profiles.csv"):
        assert profile["config"] in zoo
        json.loads((BASE / profile["config"]).read_text())
    assert zoo.count("](../../configs/final_selection/") == 30
    for route in g.read(g.F / "final_pipeline_routing.csv"):
        assert (
            "| " + route["condition"] + " | " + route["profile"] + " |"
            in (DOC / "architecture.md").read_text()
        )


def test_commands():
    guide = (DOC / "reproducibility.md").read_text()
    manifest = g.keyed(g.F / "final_reproducibility_manifest.csv")
    for k in ("rgb", "rescue", "tiles", "sync"):
        assert manifest[k]["command"] in guide
    for line in (main + "\n" + guide).splitlines():
        if "python scripts/" not in line:
            continue
        args = shlex.split(line)
        file = args[args.index("python") + 1]
        source = (BASE / file).read_text()
        if file.endswith("logxy_validate.py"):
            continue
        assert "--wandb-mode online" in line
        for arg in args:
            if arg.startswith("--"):
                assert (
                    arg in source
                    or arg
                    in (BASE / "src/forestpersons/experiment_tracking.py").read_text()
                )


def test_handover_order():
    plan = (BASE / "docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md").read_text()
    rows = [
        r
        for r in g.read(g.B / "master_research_roadmap_2026-12-10.csv")
        if r["id"].startswith("MR-15.")
    ]
    assert len(rows) >= 12
    for i, row in enumerate(rows, 1):
        assert row["id"] == f"MR-15.{i}" and row["priority"] == f"10.{i}"
        assert f"### 10.{i} " + row["research_question"] in plan
        if i > 1:
            assert row["dependencies"].startswith(f"10.{i-1}")
    assert rows[2]["current_status"] == "COMPLETE_SHOWCASE"
    assert rows[3]["research_question"] == "Final Technical Research Report"
