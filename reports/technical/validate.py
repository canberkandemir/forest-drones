"""Audit a compiled external technical report. Run from a normal Python interpreter."""

import csv, hashlib, json, re, subprocess, sys
from pathlib import Path
import pymupdf


def inspect(directory):
    w = Path(directory).resolve()
    doc = pymupdf.open(w / "main.pdf")
    body = "\n".join(pg.get_text() for pg in doc)
    log = (w / "main.log").read_text()
    aux = (w / "main.aux").read_text()
    toc = (w / "main.toc").read_text()
    assert not re.search(r"Overfull|Underfull|Missing character|Warning:|^!", log, re.M)
    assert not any(
        token in body
        for token in [
            "??",
            "\ufffd",
            "/Users/",
            "/home/",
            "TODO",
            "TBD",
            "WANDB_API_KEY",
            "BEGIN PRIVATE",
        ]
    )
    assert not re.search(r"\b20\d\d\b", doc[0].get_text())
    assert len(doc) > 0
    for pg in doc:
        assert abs(pg.rect.width - 595.28) < 1 and abs(pg.rect.height - 841.89) < 1
        assert pg.get_text().strip()
        for x, y, u, v, *_ in pg.get_text("words"):
            assert x > 30 and u < 565 and y > 18 and v < 822, (
                pg.number + 1,
                x,
                y,
                u,
                v,
            )
        for im in pg.get_image_info():
            x, y, u, v = im["bbox"]
            if not (x >= 0 and y >= 0 and u <= pg.rect.width and v <= pg.rect.height):
                # The trajectory panel uses a PDF clip rectangle on the archived composite.
                # Check the effective viewport of that image, not its uncropped canvas.
                assert "Observed identities and association quality" in pg.get_text()
                pattern = rb"cm n ([.\d]+) ([.\d]+) ([.\d]+) ([.\d]+) re W n /Im\d+ Do"
                (clip,) = re.findall(pattern, pg.read_contents())
                left, bottom, width, height = map(float, clip)
                assert 0 < left < left + width < 1 and 0 < bottom < bottom + height < 1
                visible = pymupdf.Rect(
                    x + left * (u - x), v - (bottom + height) * (v - y),
                    x + (left + width) * (u - x), v - bottom * (v - y),
                )
                assert visible in pg.rect and min(visible.width, visible.height) > 160
                assert any(
                    abs(op["scissor"] - visible) < 0.1
                    for op in pg.get_drawings(extended=True) if op["type"] == "clip"
                )
        for link in pg.get_links():
            if link["kind"] == pymupdf.LINK_GOTO:
                assert 0 <= link["page"] < len(doc)
    chapters = sorted((w / "chapters").glob("*.tex"))
    apps = sorted((w / "appendices").glob("*.tex"))
    text = "\n".join(
        z.read_text()
        for sub in ["chapters", "appendices", "shared"]
        for z in (w / sub).glob("*.tex")
    )
    citations = re.findall(r"\\cite\{([^}]+)\}", text)
    keys = [k for block in citations for k in block.split(",")]
    items = re.findall(r"\\bibitem\{([^}]+)\}", text)
    assert len(set(keys)) == len(items) and set(keys) == set(items)
    labels = re.findall(r"\\newlabel\{((?:alg|fig|tab|eq):[^}]+)\}", aux)
    assert len(labels) == len(set(labels))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", text))
    assert set(l for l in labels if not l.startswith("eq:")) == refs
    counts = {
        kind: sum(l.startswith(prefix + ":") for l in labels)
        for kind, prefix in [
            ("figures", "fig"),
            ("tables", "tab"),
            ("algorithms", "alg"),
            ("equations", "eq"),
        ]
    }
    assert counts["equations"] == 48 and counts["algorithms"] == 15
    assert len(chapters) == 27 and len(apps) == 6
    assert (
        len([r for r in doc.get_toc() if r[0] == 1 and r[1].split()[0].isdigit()]) == 27
    )
    for name, n in [
        ("claim_provenance", 25),
        ("report_ready_metrics", 49),
        ("complete_research_history", 218),
        ("negative_results_evidence_mapping", 98),
        ("final_pipeline_profiles", 30),
        ("final_pipeline_routing", 20),
        ("exhibits", counts["figures"] + counts["tables"] + 1),
    ]:
        with (w / (name + ".csv")).open() as stream:
            assert len(list(csv.DictReader(stream))) == n
    def records(name):
        with (w / (name + ".csv")).open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    for name, count in [
        ("mathematical_formulation_inventory", 48), ("algorithm_inventory", 15),
        ("missing_evidence_register", 26), ("final_checkpoint_manifest", 11),
        ("literature_to_evidence_mapping", 349),
    ]:
        assert len(records(name)) == count, name
    revision = {}
    if (w / "revision_sources.csv").is_file():
        review = records("citation_review")
        assert len(review) == len({row["key"] for row in review}) == 225
        assert {row["key"] for row in review if row["revised"] == "1"} == set(items)
        assert all(row["revised"] == "1" for row in review if row["objectives"])
        assert all(row["revised"] == "1" for row in review if row["previous"] == "1")
        sources = records("revision_sources")
        def exhibits(kind):
            return {r["exhibit"] for r in sources if r["kind"] == kind}
        assert len(exhibits("diagram")) == 17
        assert len(exhibits("chart")) == 15
        assert len(exhibits("redrawn chart")) == 4
        assert len(exhibits("table")) == 7
        assert {row["kind"][:3] + ":" + row["label"] for row in records("exhibits")
                if row["kind"] != "cover"} == {l for l in labels if l.startswith(("fig:", "tab:"))}
        for row in records("exhibits"):
            files = [row["file"]]
            digests = [row["tex_sha256"]]
            if row["media"]:
                files.extend(row["media"].split("|"))
                digests.extend(row["media_sha256"].split("|"))
            for file, digest in zip(files, digests, strict=True):
                path = (w / file).resolve()
                assert path.is_relative_to(w)
                assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, file
        revision = dict(revision=2, architecture_diagrams=24, new_vector_diagrams=17,
                        new_benchmark_charts=15, redrawn_charts=4, added_tables=7,
                        citation_review_records=225)
    result = dict(
        **revision,
        stage="10.4",
        title="Detection of People Under Dense Vegetation from Aerial Imagery Using DINOv3, Geometric Multi-View and RGB–Thermal Fusion",
        author="Canberk Kandemir",
        engine=subprocess.check_output(["tectonic", "--version"], text=True).strip(),
        backend="Pybtex parsing with IEEE-style numbered LaTeX bibliography",
        command="tectonic --keep-logs --keep-intermediates main.tex",
        pages=len(doc),
        chapters=len(chapters),
        appendices=len(apps),
        main_sections=sum(x.read_text().count("\\section{") for x in chapters),
        numbered_sections=toc.count("contentsline {section}"),
        **counts,
        citation_groups=len(citations),
        citation_instances=len(keys),
        bibliography_entries=len(items),
        canonical_records=225,
        pdf_links=sum(len(pg.get_links()) for pg in doc),
        latex_warnings=[],
        report_ready_rows=49,
        comparison_groups=24,
        claims=25,
        gaps=26,
        history=218,
        negative_records=98,
        checkpoints=11,
        profiles=30,
        routes=20,
        workbook_sheets=116,
        distribution="internal review only",
        sha256=hashlib.sha256((w / "main.pdf").read_bytes()).hexdigest()
    )
    return result


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = inspect(directory)
    (directory / "technical_report_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False))
