"""Plan report dependencies without drafting chapters or opening model artifacts."""

from collections import Counter
import json
from pathlib import Path


def generate(b, data):
    ex, lit, neg, claims, groups, m, directions = data

    def source(p):
        assert (b.BASE / p).is_file() or Path(p).name in b.outputs, p
        return p

    def check(k):
        assert set(k.split()) <= b.bibli.keys(), k

    def emit(name, rows):
        b.emit(name, rows)
        return rows

    def linked(r, field="chapter"):
        return int(r[field])

    def ref(p, a):
        text = (b.BASE / source(p)).read_text().splitlines()
        line = next((i for i, t in enumerate(text, 1) if a in t), None)
        assert line, (p, a)
        return p + "#L" + str(line)

    formulas = []
    for i, r in enumerate(b.src("formulas"), 1):
        key = r["module"]
        path = b.bibli[key]["url"] if key in b.bibli else ref("src/forestpersons/" + key + ".py", r["anchor"])
        formulas.append(dict(id=f"M{i:02}", **r, source=path))
    emit("mathematical_formulation_inventory", formulas)
    alg = []
    for i, r in enumerate(b.src("algorithms"), 1):
        check(r["keys"])
        alg.append(dict(id=f"A{i:02}", **r, location=ref(r["source"], r["anchor"])))
    emit("algorithm_inventory", alg)
    terms = emit("terminology_dictionary", b.src("terms"))
    for r in terms:
        if r["source"] not in b.bibli:
            source(r["source"])
    gaps = []
    for i, r in enumerate(b.read(b.L + "missing_unverified_references.csv")):
        gaps.append(
            dict(
                chapter=[2, 2, 2, 4, 4, 4, 13, 24, 10, 24, 6][i],
                affected=r["case"],
                gap=r["missing"],
                alternative=r["attempts"],
                action=r["resolution"],
                severity="medium",
                input=r["researcher_input"],
            )
        )
    gaps.extend(dict(**r, input="See action") for r in b.src("gaps"))
    gaps = emit(
        "missing_evidence_register",
        [
            dict(
                id=f"G{i:02}",
                **r,
                claim_block="Withhold unverified detail",
                report_block="No, retain explicit qualification",
            )
            for i, r in enumerate(gaps, 1)
        ],
    )
    methods = []
    for n, c in b.chs.items():
        if not c["registry"]:
            continue
        for e in b.ids(c["registry"]):
            x = ex[int(e[1:]) - 1]
            assert x["id"] == e
            methods.append(
                dict(
                    id=e,
                    chapter=n,
                    method=x["experiment"],
                    status=x["outcome"],
                    approach=x["architecture"],
                    scope=x["type"],
                    implementation=x["code"],
                    citation_context=x["keys"],
                    formulations=b.unique(a["id"] for a in formulas if linked(a) == n),
                    algorithm_context=b.unique(a["id"] for a in alg if linked(a) == n),
                )
            )
    emit("research_method_inventory", methods)
    figs = []
    assets = []
    for i, r in enumerate(b.src("assets"), 1):
        e = r["experiment"]
        x = ex[int(e[1:]) - 1]
        assert x["id"] == e
        a = f"V{i:02}"
        chapter = linked(r)
        name = (
            Path(r["path"])
            .stem.replace("_", " ")
            .lstrip("0123456789 ")
            .replace("mr25", "MR25")
            .replace("mr28", "MR28")
        )
        sensitive = i in {1, 2, 6, 7, 9, 10, 11, 19, 24, 25, 30, 50, 51}
        generated = i >= 52
        status = (
            "Local only pending image rights and privacy review"
            if sensitive
            else "Aggregate candidate, verify labels at final scale"
        )
        dataset = {
            1: "WiSARD",
            13: "ForestBelongings",
            52: "ForestPersons RGB holdout1200",
            53: "MR30 two simulated episodes",
        }.get(i, x["dataset"])
        src = {
            52: "docs/benchmarks/phase11_pose_season_visibility_20261119.json",
            53: next(v["source"] for v in m.values() if "temporal_tracking_analysis" in v["source"]),
        }.get(i, b.REG + "#" + e)
        domain = {"R": "Real data or software perturbation", "S": "Synthetic", "M": "Architecture only"}[
            r["domain"]
        ]
        assert len(r["sha256"]) == 64 and ".." not in r["path"] and not Path(r["path"]).is_absolute()
        figs.append(
            dict(
                id=a,
                title=name,
                chapter=chapter,
                path="outputs/" + r["path"],
                experiment=e,
                dataset=dataset,
                domain=domain,
                purpose=b.chs[chapter]["question"],
                context=r["context"],
                data=src,
                resolution=r["width"] + " × " + r["height"],
                format="PNG",
                suitability=status,
                regeneration=(
                    "Redact or replace before release"
                    if sensitive
                    else (
                        "SVG sibling available"
                        if generated
                        else "Inspect labels, crop and redraw only from verified data"
                    )
                ),
            )
        )
        assets.append(
            dict(
                id=a,
                kind="Figure",
                path=figs[-1]["path"],
                sha256=r["sha256"],
                metadata=r["metadata"],
                status=status,
            )
        )
    emit("report_figure_inventory", figs)
    tables = []
    charts = []
    for g in groups:
        cid = g["id"]
        r = claims[int(cid[1:]) - 1]
        fields = b.unique(z.split("=")[0] for z in r["metrics"].split() if "=" in z)
        tables.append(
            dict(
                id=r["table"],
                chapter=g["chapter"],
                kind="table",
                question=b.chs[g["chapter"]]["question"],
                source=r["canonical"],
                fields=fields,
                group=cid,
                caption=g["title"] + " • " + r["dataset"] + " • rows " + r["rows"],
                scope=g["restriction"],
                sufficiency="Verified rows",
            )
        )
    for r in b.src("exhibits"):
        n = linked(r)
        key = r["source"]
        is_table = r["kind"] == "table"
        out = tables if is_table else charts
        if key[0] == "V":
            p = figs[int(key[1:]) - 1]["path"]
        elif key[0] == "C":
            p = claims[int(key[1:]) - 1]["canonical"]
        else:
            p = source({"R": b.R, "F": b.F, "P": "docs/report_preparation/"}[key[0]] + key[1:] + ".csv")
        out.append(
            dict(
                id=("T" if is_table else "H") + f"{len(out)+1:02}",
                chapter=n,
                kind=r["kind"],
                question=b.chs[n]["question"],
                source=p,
                fields=r["fields"],
                group=key,
                caption=r["title"],
                scope=r["scope"],
                sufficiency=(
                    "Candidate only, verify underlying points before redraw"
                    if key.startswith("V")
                    else "Scoped extract available"
                ),
            )
        )
    emit("report_table_inventory", tables)
    emit("report_chart_inventory", charts)
    for r in tables + charts:
        p = r["source"]
        sha = next((a["sha256"] for a in assets if a["path"] == p), None)
        if not sha:
            sha = (
                b.hashlib.sha256(b.outputs[Path(p).name].encode()).hexdigest()
                if Path(p).name in b.outputs
                else b.digest(p)
            )
        assets.append(
            dict(
                id=r["id"],
                kind=r["kind"],
                path=p,
                sha256=sha,
                metadata=r["fields"],
                status="Planned from source",
            )
        )
    emit("report_asset_manifest", assets)

    def labels(rows, n):
        return ", ".join(r["id"] for r in rows if linked(r) == n)

    plan = [
        "# Technical report blueprint",
        "**Detection of People Under Dense Vegetation from Aerial Imagery Using DINOv3, Geometric Multi-View and RGB–Thermal Fusion**",
        "Audience — LogXY and Davide Baroli. Thematic planning only. Page allocations are approximate. Each pair of subsections shares the chapter question, source list, evidence restrictions and dependencies. The first sets out the design and definitions, the second tests the interpretation. Use chapter-level page estimates flexibly, roughly 40% for setup and 60% for appraisal. No duplicate results. Reuse earlier table numbers in synthesis.",
        "Each E number points to one registry owner. Consult experiment_to_report_mapping.csv for placement. C identifies exact source rows and restrictions, N negative evidence, M notation, A algorithms, T tables, V figures, H charts and G open cases. A dash means no dedicated item. Review access before selecting citations.",
    ]
    links = {
        1: "C01 C06 C09 C16",
        2: "O01–O25",
        3: "literature_to_evidence_mapping.csv",
        4: "E026 E186",
        5: "C01 C06",
        6: "E040 E064 E098",
        9: "E081 E188",
        10: "N008 E179",
        11: "E169",
        13: "E017 E110",
        23: "C01–C24",
        24: "N002–N099",
        25: "C01 C04 C07 C09 C16 C25",
        26: "C26–C28",
        27: "C01 C07 C09 C16",
        28: "references.bib",
        29: "benchmark_index.csv",
    }
    for n, c in b.chs.items():
        dep = {
            1: "Write last after 23–27",
            2: "Proposal and supervisor inventory",
            3: "2",
            4: "2–3",
            5: "4",
            6: "3–5",
            7: "4–6",
            8: "4–6",
            9: "6–8",
            10: "5–9",
            11: "6, 8, 10",
            12: "4–5",
            13: "4–5",
            14: "11, 13",
            15: "7–8, 13",
            16: "14–15",
            17: "5, 14",
            18: "7–8, 14",
            19: "13–18",
            20: "17, 19",
            21: "13–16, 20",
            22: "4–9",
            23: "5–22",
            24: "6–23",
            25: "23–24",
            26: "4–5, 23–25",
            27: "25–26",
            28: "All cited sources",
            29: "Registry and manifests",
        }[n]
        plan += [
            f"## {n}. {c['title']} · ~{c['pages']} pages",
            c["question"] + f"  Dependencies — {dep}.",
            f"### {n}.1 {c['design']}",
            "Candidate citations — "
            + (c["citations"] or "Only keys cited in the body")
            + "  \nMethods — "
            + (labels(formulas, n) or "—")
            + "  \nPseudocode — "
            + (labels(alg, n) or "—"),
            f"### {n}.2 {c['audit']}",
            "Registry — "
            + (" ".join(b.ids(c["registry"])) or "Cross-reference only")
            + "  \nEvidence — "
            + (" ".join([links.get(n, ""), labels(claims, n)]).strip() or "Registry outcomes")
            + "  \nExhibits — "
            + (" ".join(labels(y, n) for y in [tables, figs, charts]).strip() or "Cross-reference only")
            + "  \nNegative findings and limits — "
            + (
                " ".join([labels(neg, n), labels(gaps, n)]).strip()
                or "Carry forward the cited evidence restrictions."
            ),
        ]
        plan.extend(f"- {r['id']} · {r['title']} — {r['restriction']}" for r in groups if linked(r) == n)
    b.outputs["technical_report_blueprint.md"] = (
        "\n\n".join(plan).replace("~1 pages", "~1 page").replace("  \n", "\n\n") + "\n"
    )
    counts = dict(
        registry=len(ex),
        benchmark_rows=len(b.bench),
        source_files=len({v["source"] for v in b.bench.values()}),
        literature_links=len(lit),
        unique_keys=len(b.bibli),
        negative_catalog=len(neg),
        proposal=Counter(r["status"] for r in directions if r["class"] == "A"),
        directions=Counter(r["class"] for r in directions),
        claims=Counter(r["confidence"] for r in claims),
        metrics=len(m),
        comparisons=len(groups),
        terms=len(terms),
        formulas=len(formulas),
        algorithms=len(alg),
        tables=len(tables),
        charts=len(charts),
        figures=len(figs),
        gaps=len(gaps),
        pages=sum(int(c["pages"]) for c in b.chs.values()),
        profiles=len(b.final("pipeline_profiles")),
        routes=len(b.final("pipeline_routing")),
        checkpoint_records=len(b.final("checkpoint_manifest")),
        workbook_sheets=116,
        workbook_sha256="0d78e120d85d476e6bdfc00622d0a6f38f2763ab0bdbe074ba747318acb2dc1b",
        stage="10.2",
        status="Evidence planning only, limitations retained",
    )
    b.outputs["report_readiness_summary.json"] = json.dumps(counts, sort_keys=True, indent=2) + "\n"
