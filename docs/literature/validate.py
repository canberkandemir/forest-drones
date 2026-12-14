"""Recreate IEEE BibTeX from reviewed rows and validate the literature release."""

from collections import Counter
import shutil
import csv, json, re, sys, subprocess, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(None not in row and None not in row.values() for row in rows), name
    return rows


def escape(s):
    return re.sub(r"([&%#_$])", r"\\\1", s).replace("‐", "-")


def bib(rows):
    entries = []
    for r in rows:
        kind = r["type"]
        fields = {"title": "{" + escape(r["title"]) + "}"}
        author = escape(r["authors"]).replace("Ž", r"{\v Z}")
        fields["author"] = (
            author if r["kind"] == "Academic" or (r["doi"] and "," in author) else "{" + author + "}"
        )
        if r["year"]:
            fields["year"] = r["year"]
        venue = escape(r["venue"])
        if venue:
            fields[
                {"article": "journal", "inproceedings": "booktitle", "book": "publisher"}.get(
                    kind, "howpublished"
                )
            ] = venue
        for k, field in [("volume", "volume"), ("issue", "number"), ("pages", "pages")]:
            if r[k]:
                fields[field] = escape(r[k]).replace("-", "--") if k == "pages" else escape(r[k])
        if r["arxiv"]:
            fields.update(eprint=r["arxiv"], archivePrefix="arXiv")
        if r["doi"]:
            fields["doi"] = r["doi"]
        if (
            r["version"]
            and r["version"] not in ["Proceedings or journal record", "Preprint"]
            and not r["version"].startswith("Observed revision")
        ):
            fields["note"] = escape(r["version"])
        fields["url"] = r["url"]
        entries.append(
            "@"
            + kind
            + "{"
            + r["key"]
            + ",\n"
            + ",\n".join("  " + a + " = {" + b + "}" for a, b in fields.items())
            + "\n}\n"
        )
    return "\n".join(entries)


def summary(rows):
    def counts(field):
        return dict(Counter(r[field] for r in rows))

    def used(*labels):
        return sum(r["usage"].startswith(labels) for r in rows)

    academic = [r for r in rows if r["kind"] == "Academic"]
    return dict(
        total=len(rows),
        kind=counts("kind"),
        category=counts("category"),
        origin=counts("origin"),
        usage=counts("usage"),
        academic_types=dict(Counter(r["type"] for r in academic)),
        preprints=sum(r["venue"] == "arXiv" for r in academic),
        supervisor=sum(r["supervisor"] == "yes" for r in rows),
        implemented=used("Implemented", "Directly"),
        baseline=used("Used as a baseline"),
        investigated=used("Investigated but"),
        rejected=used("Investigated and rejected"),
        unsuccessful=sum(r["unsuccessful"] == "yes" for r in rows),
        gaps=len(read("missing_unverified_references")),
        duplicates=dict(Counter(r["decision"] for r in read("duplicate_reference_audit"))),
        without_doi=sum(not r["doi"] for r in rows),
        undated=sum(not r["year"] for r in rows),
        academic_without_doi=sum(not r["doi"] for r in academic),
        access=dict(Counter(r["access"] for r in read("literature_verification"))),
        mappings=len(read("literature_experiment_mapping")),
        components=len(read("scientific_attribution_audit")),
    )


def validate(rows):
    keys = {r["key"] for r in rows}
    for field in ("key", "url", "doi", "arxiv"):
        vals = [r[field].lower() for r in rows if r[field]]
        assert len(set(vals)) == len(vals), field
    for r in rows:
        assert re.fullmatch("[a-zA-Z][a-zA-Z0-9]+", r["key"])
        assert r["authors"] and r["title"] and re.fullmatch(r"https://[^\s{}]+", r["url"]), r["key"]
        assert r["kind"] != "Academic" or re.fullmatch(r"\d{4}", r["year"])
        assert not r["doi"] or r["url"] == "https://doi.org/" + r["doi"]
        assert not r["related_paper"] or r["related_paper"] in keys
    for name in ["verification", "usage_mapping", "experiment_mapping", "report_section_mapping"]:
        table = read("literature_" + name)
        assert {r["key"] for r in table} == keys
        assert name == "experiment_mapping" or len(table) == len(keys)
    for name, kind in [
        ("dataset_reference_inventory", "Dataset"),
        ("software_technical_references", "Technical"),
    ]:
        assert {r["key"] for r in read(name)} == {r["key"] for r in rows if r["kind"] == kind}
    for r in read("scientific_attribution_audit"):
        assert set(r["keys"].split()) <= keys
    for name in ["duplicate_reference_audit", "supervisor_reference_inventory"]:
        assert all(r["key"] in keys for r in read(name))
    for r in read("literature_experiment_mapping"):
        for field in ["implementation", "artifact", "report"]:
            for path in filter(None, r[field].split(" | ")):
                assert (ROOT.parents[1] / path.split("#")[0]).is_file(), path


def compile_test(rows):
    import pymupdf

    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for file in ("references.bib", "citation_test.tex"):
            shutil.copyfile(ROOT / file, work / file)
        subprocess.run(
            ["tectonic", "--keep-intermediates", "--keep-logs", "citation_test.tex"], cwd=work, check=True
        )
        aux = (work / "citation_test.aux").read_text()
        assert Counter(re.findall(r"\\bibcite\{([^}]+)", aux)) == Counter(r["key"] for r in rows)
        for ext in ["blg", "log"]:
            assert not re.search(
                "Warning:|Warning--|undefined|Missing character",
                (work / ("citation_test." + ext)).read_text(),
            )
        with pymupdf.open(work / "citation_test.pdf") as pdf:
            links = [link for page in pdf for link in page.get_links()]
            assert {r["url"] for r in rows} == {x["uri"] for x in links if "uri" in x}
            internal = [x for x in links if 0 <= x.get("page", -1) < len(pdf)]
            assert len(internal) == 3 and len({str(x["to"]) for x in internal}) == 3
            print(len(pdf), "pages, verified three citation targets and", len(rows), "source URLs")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    rows = read("literature_inventory")
    validate(rows)
    for filename, content in [
        ("references.bib", bib(rows)),
        ("bibliography_summary.json", json.dumps(summary(rows), indent=2, sort_keys=True) + "\n"),
    ]:
        path = ROOT / filename
        if args.rebuild:
            path.write_text(content, encoding="utf8")
        assert path.read_text(encoding="utf8") == content, filename
    if args.compile:
        compile_test(rows)
    print(len(rows), "verified records")


if __name__ == "__main__":
    main()
